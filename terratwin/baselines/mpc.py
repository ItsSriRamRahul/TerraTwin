"""Model predictive control (receding horizon) with the cross-entropy method.

Every day, for every farm:
  1. take the current soil state and today's weather forecast (same forecast the RL agent sees);
  2. search 7-day per-zone pump-hour plans with CEM, simulating each candidate in the twin;
  3. execute only day 1, then replan tomorrow.

Plan cost = yield loss + water + energy + deep percolation (₹), plus a terminal value
on the soil-water deficit left at the end of the horizon (valued at the cost of pumping
it back), so the planner does not drain the soil for free just beyond its horizon.

``oracle=True`` replaces the forecast with the true future weather and power (an upper bound).
Otherwise future power follows ``EnvConfig.power_info``.

Note: MPC reads the twin's true state (soil depletion per cell, parameters). That is
generous, and appropriate for the fully observed curriculum stages.
"""

from __future__ import annotations

import numpy as np

from ..envs.irrigation import IrrigationVecEnv
from .rules import joint_action
from ..twin.crop import adjusted_p
from ..twin.water_balance import effective_rain, grow_roots, water_balance_step
from ..twin.yield_response import daily_yield_loss


class MPC:
    def __init__(self, horizon=7, pop=64, elites=8, iters=5, oracle=False, seed=0):
        self.h, self.pop, self.elites, self.iters, self.oracle = horizon, pop, elites, iters, oracle
        self.rng = np.random.default_rng(seed)
        self.name = "mpc_oracle" if oracle else "mpc"
        self.mu = None

    def reset(self, env):
        self.mu = None

    def _horizon_inputs(self, env: IrrigationVecEnv):
        N, H, T = env.n, self.h, env.cfg.t_max
        days = env.t[:, None] + np.arange(H)[None, :]  # (N, H)
        dclip = np.minimum(days, T - 1)
        take = lambda a: np.take_along_axis(a, dclip, 1)  # noqa: E731
        alive = days < env.season_len[:, None]
        if self.oracle:
            et0 = np.take_along_axis(env.et0, days, 1)
            rain = np.take_along_axis(env.rain, days, 1)
        else:
            et0_fc, rain_fc = env.forecast()
            et0, rain = et0_fc[:, :H], rain_fc[:, :H]
        kc = np.where(alive, take(env.kc), 0.0)
        return dict(
            et0=et0, rain=rain, kc=kc, zr=take(env.zr), ky=np.where(alive, take(env.ky), 0.0),
            stage=np.maximum(take(env.stage), 0),
            power=self._power(env, days), alive=alive,
            beyond=(env.t + H) < env.season_len,
        )

    def _power(self, env: IrrigationVecEnv, days):
        """Power hours over the horizon: today's realised hours, then what ``power_info`` allows.
        The oracle planner always sees the realised future (an upper bound)."""
        real = np.take_along_axis(env.power, days, 1)
        if self.oracle or env.cfg.power_info == "oracle":
            return real
        return np.concatenate([real[:, :1], np.repeat(env.power_exp[:, None], days.shape[1] - 1, 1)], 1)

    def _cost(self, env: IrrigationVecEnv, hrs, inp):
        """hrs: (N, P, H, Z) → cost (N, P) in ₹."""
        c, pr = env.cfg, env.cfg.prices
        N, P, H, Z = hrs.shape
        ar = np.arange(N)
        dr = np.broadcast_to(env.dr[:, None], (N, P) + env.dr.shape[1:]).copy()
        taw = env.taw[:, None]
        valid = env.valid[:, None]
        area = env.area[:, None]
        value_ha = (pr.maize_rs_per_kg * env.ym)[:, None, None]
        cost = np.zeros((N, P))
        for k in range(H):
            h = hrs[:, :, k]  # (N, P, Z)
            etc = (inp["kc"][:, k] * inp["et0"][:, k])[:, None, None, None]
            p = adjusted_p(c.crop.p_base, etc)
            taw_new = env.taw_per_m[:, None] * inp["zr"][:, k][:, None, None, None]
            dr = grow_roots(dr, taw, taw_new, env.subsoil[:, None, None, None])
            taw = taw_new
            gross = env.q[:, None] * h / np.maximum(env.area[:, None] * 10.0, 1e-9)
            irr = (gross * env.eff[:, None])[..., None] * env.unif[:, None]
            rain_eff = effective_rain(inp["rain"][:, k], env.max_inf)[:, None, None, None]
            ws = water_balance_step(dr, taw, p, etc, rain_eff, irr)
            dr = ws.dr
            etc_tot = env.etc_stage[ar, inp["stage"][:, k]][:, None, None]
            loss = daily_yield_loss(inp["ky"][:, k][:, None, None], etc[..., 0],
                                    ws.eta.mean(-1), etc_tot) * valid
            cost += (value_ha * area * loss).sum(-1)
            cost += pr.water_rs_per_m3 * (env.q[:, None] * h).sum(-1)
            cost += pr.energy_rs_per_kwh * (env.kw[:, None] * h).sum(-1)
            cost += pr.dp_rs_per_m3 * (ws.dp.mean(-1) * area * 10.0).sum(-1)
        # Terminal value of the remaining deficit (₹ to pump it back), if the season continues
        rs_per_mm = (10.0 * env.area * (pr.water_rs_per_m3 + env.kw / np.maximum(env.q, 1e-9)
                                        * pr.energy_rs_per_kwh) / np.maximum(env.eff, 1e-9))
        term = (rs_per_mm[:, None] * dr.mean(-1) * valid).sum(-1)
        return cost + term * inp["beyond"][:, None]

    def __call__(self, obs, env: IrrigationVecEnv):
        N, H, Z, P = env.n, self.h, env.cfg.z_max, self.pop
        inp = self._horizon_inputs(env)
        maxh = np.where(env.valid[:, None, :],
                        np.minimum(env.hmax[:, None, :], inp["power"][:, :, None]), 0.0)
        maxh = maxh * inp["alive"][:, :, None]  # (N, H, Z)
        cap = env.n_sim[:, None] * inp["power"]  # (N, H)

        if self.mu is None or self.mu.shape != maxh.shape:
            mu = 0.5 * maxh
        else:  # warm start: shift yesterday's plan by one day
            mu = np.concatenate([self.mu[:, 1:], self.mu[:, -1:]], axis=1)
        sigma = 0.5 * maxh + 1e-3

        for _ in range(self.iters):
            s = mu[:, None] + sigma[:, None] * self.rng.standard_normal((N, P, H, Z))
            s[:, 0] = mu  # keep the current mean in the population
            s = np.clip(s, 0.0, maxh[:, None])
            tot = s.sum(-1)
            s *= np.minimum(1.0, cap[:, None] / np.maximum(tot, 1e-9))[..., None]
            cost = self._cost(env, s, inp)
            el = np.argsort(cost, axis=1)[:, : self.elites]
            e = np.take_along_axis(s, el[:, :, None, None], 1)
            mu, sigma = e.mean(1), e.std(1) + 1e-3
        self.mu = mu

        # Quantise day 1 to the nearest valid duration level
        want = mu[:, 0]
        lv = env.levels
        idx = np.abs(want[..., None] - lv[None, None, :]).argmin(-1)
        h_idx = np.minimum(idx, obs["action_mask"][..., :: env.kn].sum(-1) - 1)
        return joint_action(h_idx, obs, env)
