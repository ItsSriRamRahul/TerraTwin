"""Batched torch version of ``baselines/mpc.py`` (Phase 3 C7).

Same algorithm and the same plan cost as the NumPy ``MPC``: CEM over 7-day per-zone pump-hour
plans, each candidate simulated in the twin, execute day 1, replan. All farms and all candidate
plans are one batch of tensors, so the whole search runs on the GPU (or MPS/CPU) with no
per-farm Python loop.

Differences from the NumPy MPC, by design:
* float32 (the torch env's dtype) instead of float64;
* its own random generator, so a full search does not reproduce the NumPy plans draw for draw.
  The parity test therefore checks the *cost* on identical plans, not the search trajectory.

Works on ``TorchIrrigationVecEnv``. ``tests/test_mpc_torch.py`` checks the cost against the
NumPy implementation; ``scripts/bench_mpc.py`` measures the speed-up.
"""

from __future__ import annotations

import torch

from ..envs.irrigation_torch import TorchIrrigationVecEnv


class TorchMPC:
    def __init__(self, horizon=7, pop=64, elites=8, iters=5, oracle=False, seed=0, device="cuda"):
        self.h, self.pop, self.elites, self.iters, self.oracle = horizon, pop, elites, iters, oracle
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.name = "mpc_oracle_torch" if oracle else "mpc_torch"
        self.mu = None

    def reset(self, env=None):
        self.mu = None

    # ------------------------------------------------------------------ inputs
    def _horizon_inputs(self, env: TorchIrrigationVecEnv):
        H, T = self.h, env.cfg.t_max
        dt = env.dt
        days = env.t[:, None] + torch.arange(H, device=self.dev)[None, :]  # (N, H)
        dclip = days.clamp(max=T - 1)
        take = lambda a: torch.gather(a, 1, dclip)  # noqa: E731
        alive = days < env.season_len[:, None]
        if self.oracle:
            et0 = torch.gather(env.et0, 1, days)
            rain = torch.gather(env.rain, 1, days)
        else:
            et0_fc, rain_fc = env.forecast()
            et0, rain = et0_fc[:, :H], rain_fc[:, :H]
        real = torch.gather(env.power, 1, days)
        if self.oracle or env.cfg.power_info == "oracle":
            power = real
        else:
            exp = env.power_exp[:, None].expand(-1, H - 1)
            power = torch.cat([real[:, :1], exp], 1)
        return dict(
            et0=et0, rain=rain,
            kc=torch.where(alive, take(env.kc), torch.zeros((), dtype=dt, device=self.dev)),
            zr=take(env.zr),
            ky=torch.where(alive, take(env.ky), torch.zeros((), dtype=dt, device=self.dev)),
            stage=take(env.stage).clamp(min=0),
            power=power, alive=alive,
            beyond=((env.t + H) < env.season_len).to(dt),
        )

    # ------------------------------------------------------------------ cost
    def _cost(self, env: TorchIrrigationVecEnv, hrs: torch.Tensor, inp: dict) -> torch.Tensor:
        """hrs: (N, P, H, Z) pump hours → cost (N, P) in ₹ (same terms as ``MPC._cost``)."""
        c, pr = env.cfg, env.cfg.prices
        N, P, H, Z = hrs.shape
        ar = env.arN
        clamp = lambda x, m: x.clamp(min=m)  # noqa: E731
        dr = env.dr[:, None].expand(N, P, *env.dr.shape[1:]).clone()  # (N, P, Z, C)
        taw = env.taw[:, None]  # (N, 1, Z, C)
        valid = env.valid[:, None].to(env.dt)  # (N, 1, Z)
        area = env.area[:, None]  # (N, 1, Z)
        value_ha = (pr.maize_rs_per_kg * env.ym)[:, None, None]  # (N, 1, 1)
        q_, eff_, kw_ = env.q[:, None], env.eff[:, None], env.kw[:, None]
        cost = torch.zeros((N, P), dtype=env.dt, device=self.dev)
        for k in range(H):
            h = hrs[:, :, k]  # (N, P, Z)
            etc = (inp["kc"][:, k] * inp["et0"][:, k])[:, None, None, None]  # (N, 1, 1, 1)
            p = env._adjusted_p(c.crop.p_base, etc)
            taw_new = env.taw_per_m[:, None] * inp["zr"][:, k][:, None, None, None]  # (N, 1, Z, C)
            # grow_roots
            dr = dr + (taw_new - taw).clamp(min=0.0) * env.subsoil[:, None, None, None]
            taw = taw_new
            gross = q_ * h / clamp(area * 10.0, 1e-9)  # (N, P, Z)
            irr = (gross * eff_)[..., None] * env.unif[:, None]  # (N, P, Z, C)
            rain_eff = torch.minimum(inp["rain"][:, k], env.max_inf)[:, None, None, None]
            # water_balance_step (FAO-56 eq. 85)
            raw = p * taw
            ks = torch.where(dr <= raw, 1.0, (taw - dr) / clamp((1.0 - p) * taw, 1e-9)).clamp(0.0, 1.0)
            eta = ks * etc
            dr_new = dr - rain_eff - irr + eta
            dp = clamp(-dr_new, 0.0)
            dr = torch.minimum(clamp(dr_new, 0.0), taw)
            etc_tot = env.etc_stage[ar, inp["stage"][:, k]][:, None, None]  # (N, 1, 1)
            loss = (inp["ky"][:, k][:, None, None] * (etc[..., 0] - eta.mean(-1))
                    / clamp(etc_tot, 1e-9)) * valid  # (N, P, Z)
            cost = cost + (value_ha * area * loss).sum(-1)
            cost = cost + pr.water_rs_per_m3 * (q_ * h).sum(-1)
            cost = cost + pr.energy_rs_per_kwh * (kw_ * h).sum(-1)
            cost = cost + pr.dp_rs_per_m3 * (dp.mean(-1) * area * 10.0).sum(-1)
        # Terminal value of the remaining deficit (₹ to pump it back), if the season continues
        q_safe = clamp(env.q, 1e-9)
        rs_per_mm = 10.0 * env.area * (pr.water_rs_per_m3 + env.kw / q_safe * pr.energy_rs_per_kwh) \
            / clamp(env.eff, 1e-9)
        term = (rs_per_mm[:, None] * dr.mean(-1) * valid).sum(-1)
        return cost + term * inp["beyond"][:, None]

    # ------------------------------------------------------------------ search
    def __call__(self, obs, env: TorchIrrigationVecEnv) -> torch.Tensor:
        N, H, Z, P = env.n, self.h, env.cfg.z_max, self.pop
        dt = env.dt
        inp = self._horizon_inputs(env)
        maxh = torch.where(env.valid[:, None, :], torch.minimum(env.hmax[:, None, :], inp["power"][:, :, None]),
                           torch.zeros((), dtype=dt, device=self.dev))
        maxh = maxh * inp["alive"][:, :, None].to(dt)  # (N, H, Z)
        cap = env.n_sim[:, None].to(dt) * inp["power"]  # (N, H)

        if self.mu is None or self.mu.shape != maxh.shape:
            mu = 0.5 * maxh
        else:  # warm start: shift yesterday's plan by one day
            mu = torch.cat([self.mu[:, 1:], self.mu[:, -1:]], 1)
        sigma = 0.5 * maxh + 1e-3

        for _ in range(self.iters):
            noise = torch.randn((N, P, H, Z), generator=self.gen, device=self.dev, dtype=dt)
            s = mu[:, None] + sigma[:, None] * noise
            s[:, 0] = mu  # keep the current mean in the population
            s = torch.minimum(s.clamp(min=0.0), maxh[:, None])
            tot = s.sum(-1)
            s = s * torch.clamp(cap[:, None] / tot.clamp(min=1e-9), max=1.0)[..., None]
            cost = self._cost(env, s, inp)
            el = torch.argsort(cost, dim=1)[:, : self.elites]
            e = torch.gather(s, 1, el[:, :, None, None].expand(N, self.elites, H, Z))
            mu, sigma = e.mean(1), e.std(1, unbiased=False) + 1e-3
        self.mu = mu

        # Quantise day 1 to the nearest valid duration level
        want = mu[:, 0]
        idx = (want[..., None] - env.levels).abs().argmin(-1)
        n_ok = env.action_mask()[..., :: env.kn].sum(-1)
        h_idx = torch.minimum(idx, n_ok - 1).long()
        return _joint_torch(h_idx, env)


def _joint_torch(h_idx, env):
    """GPU twin of ``rules.joint_action``: hours index → joint action with the N-split schedule."""
    kn = env.kn
    if kn == 1:
        return h_idx
    top = kn - 1
    events = sum((env.t[:, None] >= d).to(torch.float32) for d in (20, 35, 50, 65))
    target = env.nlev[top] * events
    want = (env.n_applied < target - 1e-6) & (h_idx > 0) & env.valid
    return h_idx * kn + torch.where(want, top, 0)
