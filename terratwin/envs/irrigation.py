"""IrrigationScheduleEnv: daily per-zone drip scheduling, one pump per zone.

``IrrigationVecEnv`` is natively vectorised (N farms stepped together in NumPy) and is
what training and evaluation use. ``IrrigationScheduleEnv`` wraps a single farm as a
standard ``gymnasium.Env`` (for env_checker and quick experiments).

Spec: docs/plans/rl-v1-irrigation.md §5.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

from ..twin.crop import FLOWERING, KY_STAGE_NAMES, MAIZE_RABI, CropParams, adjusted_p, crop_curves
from ..twin.nitrogen import UREA_N_FRACTION, NParams, n_day, n_rel_factor
from ..twin.params import FarmRanges, expected_power_hours, sample_farm, sample_power_hours
from ..twin.water_balance import effective_rain, grow_roots, water_balance_step
from ..twin.weather import WeatherBank
from ..twin.yield_response import daily_yield_loss, relative_yield, stage_etc_totals

N_STAGES = len(KY_STAGE_NAMES)


@dataclass
class Prices:
    # Sourced values (update yearly; see docs/plans/rl-v1-irrigation.md §4):
    maize_rs_per_kg: float = 24.10  # Maize MSP kharif 2026-27 ₹2,410/q (Cabinet, May 2026)
    energy_rs_per_kwh: float = 5.33  # Telangana APPC 2025-26, TGERC (power procurement cost; farm power is free to the farmer)
    # Water price set to 0: farmers pay no groundwater cash price in TS/AP; pumping is already charged via energy_rs_per_kwh.
    # A groundwater shadow price is a policy choice, not a measured cost, so it is off by default.
    water_rs_per_m3: float = 0.0
    # UNSOURCED placeholders, kept until a real source is found:
    dp_rs_per_m3: float = 2.0  # extra cost of deep percolation (leached nutrients)
    infeasible_rs_per_h: float = 50.0  # requesting more pump-hours than power allows
    # Fertilizer (v2 N fertigation; not used by the v1 water-only env yet). Sourced:
    urea_rs_per_kg: float = 242.0 / 45.0  # urea MRP ₹242 per 45 kg bag, Nov 2026 (₹266.5 in Apr 2026 per ANI: confirm on DoF site)
    dap_rs_per_kg: float = 1350.0 / 50.0  # DAP MRP ₹1,350 per 50 kg bag, held for Kharif 2026 (PIB)
    # Cost per kg of N leached below the root zone. Sourced: median US$0.54/kg N for nitrate
    # contamination of freshwater (Preza-Fontes et al. 2023, Agricultural & Environmental Letters),
    # converted at ₹94/US$ (OFX, Oct 2026; check the current rate). A damage cost, not a farmer cost.
    n_leach_rs_per_kg: float = 0.54 * 94.0


DEFAULT_PRICES = Prices()


@dataclass
class EnvConfig:
    z_max: int = 8
    cells_per_zone: int = 16
    hours_levels: tuple[float, ...] = (0, 1, 2, 3, 4, 6, 8)
    t_max: int = 150
    forecast_days: int = 7
    years: tuple[int, int] | None = (1991, 2014)
    sites: list[str] | None = None
    n_zones: int | None = None  # fixed zone count (curriculum); None = sample from farm ranges
    forecast_noise: float = 0.0  # 0 = perfect forecast, 1 = realistic
    obs_noise: float = 0.0  # std of noise on observed depletion fraction
    # What the policy/planner knows about power on future days:
    #   "oracle"   = the realised hours, including unplanned outages (v1 behaviour; leaks the future)
    #   "schedule" = the published schedule minus the mean outage (what a real farm can know)
    # Today's realised hours are known in both modes (they set the action mask and the cap).
    power_info: str = "oracle"
    # Per-zone history appended to the zone features: for each of the last ``history_days`` days
    # (most recent first), the observed depletion at the start of that day and the pump hours / 8.
    history_days: int = 0
    fail_loss: float = 0.9  # terminate if farm relative-yield loss exceeds this
    farm: FarmRanges = field(default_factory=FarmRanges)
    prices: Prices = field(default_factory=Prices)
    crop: CropParams = MAIZE_RABI
    # None = v1 (water only). Set to NParams() for v2: each action also picks a fertigation N dose.
    nitrogen: NParams | None = None


ZONE_FEATURES = [
    "dep_mean", "dep_p90", "p", "taw_mm/200", "kc", "zr/zr_max", "ky_today/1.5",
    "ky_next14/1.5", "area_ha", "mm_per_h/2", "max_h/8", "last_h/8", "cum_loss",
    "refill_h/8", "valid",
]
N_ZONE_F = len(ZONE_FEATURES)


def n_zone_features(cfg: "EnvConfig") -> int:
    return N_ZONE_F + 2 * cfg.history_days + (2 if cfg.nitrogen is not None else 0)


def n_farm_features(cfg: EnvConfig) -> int:
    return 4 + 3 + 2 * cfg.forecast_days + 1 + 4 + 2 + (1 if cfg.nitrogen is not None else 0)


class IrrigationVecEnv:
    """N farms stepped in lock-step. Auto-resets finished farms.

    Observations are a dict of float32 arrays:
      ``zones`` (N, Z_max, F), ``farm`` (N, S), ``zone_mask`` (N, Z_max),
      ``action_mask`` (N, Z_max, K).
    Actions: int array (N, Z_max) of duration-level indices.
    """

    def __init__(self, num_envs: int, cfg: EnvConfig | None = None, bank: WeatherBank | None = None,
                 seed: int = 0, autoreset: bool = True):
        self.cfg = cfg or EnvConfig()
        self.n = num_envs
        self.autoreset = autoreset
        full = bank or WeatherBank.load()
        self.bank = full.subset(self.cfg.years, self.cfg.sites)
        self.levels = np.asarray(self.cfg.hours_levels, dtype=float)
        self.kh = len(self.levels)
        self.use_n = self.cfg.nitrogen is not None
        self.nlev = np.asarray(self.cfg.nitrogen.levels, float) if self.use_n else np.zeros(1)
        self.kn = len(self.nlev)
        self.k = self.kh * self.kn  # joint action index = hours_idx * kn + n_idx
        self.f_zone = n_zone_features(self.cfg)
        self.f_farm = n_farm_features(self.cfg)
        self._seed_seq = np.random.SeedSequence(seed)
        self._alloc()

    # ------------------------------------------------------------------ setup
    def _alloc(self):
        c = self.cfg
        N, Z, C, T, F = self.n, c.z_max, c.cells_per_zone, c.t_max, c.forecast_days
        f = lambda *s: np.zeros(s)  # noqa: E731
        self.t = np.zeros(N, int)
        self.season_len = np.zeros(N, int)
        self.season_idx = np.zeros(N, int)
        self.kc, self.zr, self.ky, self.ky_ahead = f(N, T), f(N, T), f(N, T), f(N, T)
        self.stage = np.full((N, T), -1, int)
        self.et0, self.rain, self.power = f(N, T + F), f(N, T + F), f(N, T + F)
        self.power_exp = f(N)
        self.hist = f(N, Z, c.history_days, 2)
        self.fc_et0_mult, self.fc_rain_mult = np.ones((N, T, F)), np.ones((N, T, F))
        self.fc_rain_miss = np.zeros((N, T, F), bool)
        self.fc_rain_false = f(N, T, F)
        self.obs_eps = f(N, T, Z)
        self.etc_stage = f(N, N_STAGES)
        self.valid = np.zeros((N, Z), bool)
        self.area, self.q, self.hmax, self.kw, self.eff = f(N, Z), f(N, Z), f(N, Z), f(N, Z), f(N, Z)
        self.last_h, self.cum_loss = f(N, Z), f(N, Z)
        self.taw_per_m, self.unif = np.ones((N, Z, C)), np.ones((N, Z, C))
        self.dr, self.taw = f(N, Z, C), np.ones((N, Z, C))
        self.eta_stage = f(N, Z, C, N_STAGES)
        self.ym, self.max_inf, self.subsoil = f(N), f(N), f(N)
        self.n_sim, self.n_zones = np.ones(N, int), np.ones(N, int)
        self.n_soil, self.n_up_cum, self.n_applied = f(N, Z), f(N, Z), f(N, Z)
        self.n_share = f(N, T)  # ETc share of the season per day (N-demand weights)
        self.acc = {k: f(N) for k in (
            "water_m3", "energy_kwh", "pump_h", "dp_m3", "irr_mm", "rain_eff_mm", "reward_rs",
            "stress_days_flowering", "infeasible_h", "yield_loss_rs", "water_rs", "energy_rs", "dp_rs",
            "n_kg", "n_up_kg", "n_leach_kg", "n_cost_rs", "n_leach_rs")}

    def _reset_one(self, i: int, rng: np.random.Generator, season: int | None):
        c, Z, C, T, F = self.cfg, self.cfg.z_max, self.cfg.cells_per_zone, self.cfg.t_max, self.cfg.forecast_days
        farm = sample_farm(rng, c.farm, C, n_zones=c.n_zones)
        z = farm.n_zones
        if z > Z:
            raise ValueError(f"farm has {z} zones > z_max={Z}")
        s = int(rng.integers(self.bank.n)) if season is None else int(season)
        self.season_idx[i] = s

        cc = crop_curves(c.crop, np.array([farm.stretch]), np.array([farm.kc_mid]), T)
        self.season_len[i] = cc.season_len[0]
        self.kc[i], self.zr[i], self.ky[i], self.stage[i] = cc.kc[0], cc.zr[0], cc.ky[0], cc.ky_stage_id[0]
        ahead = self.ky[i].copy()
        for k in range(1, 14):
            ahead[:-k] = np.maximum(ahead[:-k], self.ky[i, k:])
        self.ky_ahead[i] = ahead

        off = farm.sowing_offset
        self.et0[i] = self.bank.et0[s, off : off + T + F]
        self.rain[i] = self.bank.rain[s, off : off + T + F]
        self.power[i] = sample_power_hours(rng, farm.power_profile, T + F)
        self.power_exp[i] = expected_power_hours(farm.power_profile)
        etc = self.kc[i] * self.et0[i, :T]
        self.etc_stage[i] = stage_etc_totals(etc[None], self.stage[i][None], N_STAGES)[0]
        in_season = np.arange(T) < self.season_len[i]
        self.n_share[i] = np.where(in_season, etc, 0.0) / max(etc[in_season].sum(), 1e-9)

        # Forecast errors (pre-sampled → identical across policies for the same seed)
        nz = c.forecast_noise
        lead = np.arange(F)[None, :]
        self.fc_et0_mult[i] = 1.0 + nz * 0.08 * np.sqrt(lead + 1) * rng.standard_normal((T, F))
        self.fc_rain_mult[i] = np.exp(nz * 0.6 * rng.standard_normal((T, F)))
        self.fc_rain_miss[i] = rng.random((T, F)) < nz * 0.04 * (lead + 1)
        self.fc_rain_false[i] = np.where(rng.random((T, F)) < nz * 0.03, rng.exponential(6.0, (T, F)), 0.0)
        self.obs_eps[i] = c.obs_noise * rng.standard_normal((T, Z))

        self.valid[i] = False
        self.valid[i, :z] = True
        for arr, val in ((self.area, farm.area_ha), (self.q, farm.pump_q), (self.hmax, farm.pump_max_h),
                         (self.kw, farm.pump_kw), (self.eff, farm.efficiency)):
            arr[i] = 0.0
            arr[i, :z] = val
        self.taw_per_m[i] = 1.0
        self.taw_per_m[i, :z] = farm.taw_per_m
        self.unif[i] = 1.0
        self.unif[i, :z] = farm.uniformity
        self.taw[i] = self.taw_per_m[i] * self.zr[i, 0]
        self.dr[i] = farm.init_dep_frac * self.taw[i]
        self.eta_stage[i] = 0.0
        self.last_h[i] = 0.0
        self.hist[i] = 0.0
        self.cum_loss[i] = 0.0
        self.n_soil[i] = (self.cfg.nitrogen.init_n if self.use_n else 0.0) * self.valid[i]
        self.n_up_cum[i] = 0.0
        self.n_applied[i] = 0.0
        self.ym[i], self.max_inf[i], self.subsoil[i] = farm.ym_kg_ha, farm.max_infiltration, farm.subsoil_dep_frac
        self.n_sim[i], self.n_zones[i] = farm.max_simultaneous, z
        self.t[i] = 0
        for v in self.acc.values():
            v[i] = 0.0

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Reset all farms.

        ``options`` may contain ``seeds`` (per-farm int seeds) and ``season_idx``
        (per-farm index into the weather bank) for reproducible evaluation.
        """
        options = options or {}
        if seed is not None:
            self._seed_seq = np.random.SeedSequence(seed)
        seeds = options.get("seeds")
        seasons = options.get("season_idx")
        for i in range(self.n):
            rng = np.random.default_rng(seeds[i] if seeds is not None else self._seed_seq.spawn(1)[0])
            self._reset_one(i, rng, None if seasons is None else seasons[i])
        self.done = np.zeros(self.n, bool)
        return self._obs()

    # ------------------------------------------------------------------ helpers
    def _row(self, a2d, offset=0):
        """a2d[n, t[n] + offset] for every env (clipped to array length)."""
        idx = np.minimum(self.t + offset, a2d.shape[1] - 1)
        return a2d[np.arange(self.n), idx]

    def forecast(self):
        """(et0_fc, rain_fc), each (N, F): forecasts issued this morning for days t..t+F-1."""
        F, ar = self.cfg.forecast_days, np.arange(self.n)
        tt = np.minimum(self.t, self.cfg.t_max - 1)
        idx = self.t[:, None] + np.arange(F)[None, :]
        et0_true = np.take_along_axis(self.et0, idx, 1)
        rain_true = np.take_along_axis(self.rain, idx, 1)
        et0_fc = np.maximum(et0_true * self.fc_et0_mult[ar, tt], 0.0)
        rain_fc = np.where(self.fc_rain_miss[ar, tt], 0.0, rain_true * self.fc_rain_mult[ar, tt])
        return et0_fc, rain_fc + self.fc_rain_false[ar, tt]

    def power_ahead(self, k: int) -> np.ndarray:
        """(N,) power hours the agent can expect on day t+k. k = 0 is today (always realised)."""
        if k == 0 or self.cfg.power_info == "oracle":
            return self._row(self.power, k)
        if self.cfg.power_info == "schedule":
            return self.power_exp.copy()
        raise ValueError(f"unknown power_info {self.cfg.power_info!r}")

    def max_hours_today(self):
        """Per-zone feasible hours today: min(borewell limit, power window). (N, Z)"""
        p = self._row(self.power)[:, None]
        return np.where(self.valid, np.minimum(self.hmax, p), 0.0)

    def action_mask(self):
        hok = self.levels[None, None, :] <= self.max_hours_today()[:, :, None] + 1e-9  # (N, Z, kh)
        if self.kn == 1:
            return hok
        m = np.zeros(hok.shape[:2] + (self.kh, self.kn), bool)
        m[..., 0] = hok  # no fertigation: any feasible hours level
        m[..., 1:, 1:] = hok[..., 1:, None]  # a N dose needs a pump run (hours > 0)
        return m.reshape(hok.shape[:2] + (self.k,))

    def hours_index(self, action):
        """Hours-level index of joint actions (any shape)."""
        return np.asarray(action) // self.kn

    def dose_index(self, action):
        """Fertigation-level index of joint actions (any shape)."""
        return np.asarray(action) % self.kn

    def mm_per_hour(self):
        """Net mm/h reaching the zone (mean over cells) per pump-hour. (N, Z)"""
        return np.where(self.valid, self.q * self.eff / np.maximum(self.area * 10.0, 1e-9), 0.0)

    def _obs(self):
        c, N, Z = self.cfg, self.n, self.cfg.z_max
        tt = np.minimum(self.t, c.t_max - 1)
        ar = np.arange(N)
        et0_fc, rain_fc = self.forecast()
        kc_t = self.kc[ar, tt]
        p = adjusted_p(c.crop.p_base, kc_t * et0_fc[:, 0])

        dep = self.dr / np.maximum(self.taw, 1e-9)
        dep_mean = dep.mean(-1) + self.obs_eps[ar, tt]
        dep_p90 = dep_mean + 1.28 * dep.std(-1)
        taw_mean = self.taw.mean(-1)
        mmh = self.mm_per_hour()
        zf = np.stack([
            np.clip(dep_mean, 0, 1.2), np.clip(dep_p90, 0, 1.2),
            np.broadcast_to(p[:, None], (N, Z)),
            taw_mean / 200.0,
            np.broadcast_to(kc_t[:, None], (N, Z)),
            np.broadcast_to((self.zr[ar, tt] / c.crop.zr_max)[:, None], (N, Z)),
            np.broadcast_to((self.ky[ar, tt] / 1.5)[:, None], (N, Z)),
            np.broadcast_to((self.ky_ahead[ar, tt] / 1.5)[:, None], (N, Z)),
            self.area, mmh / 2.0, self.hmax / 8.0, self.last_h / 8.0, self.cum_loss,
            np.clip(np.clip(dep_mean, 0, 1) * taw_mean / np.maximum(mmh, 1e-3) / 8.0, 0, 3),
            self.valid.astype(float),
        ], axis=-1)
        if c.history_days:
            zf = np.concatenate([zf, self.hist.reshape(N, Z, -1)], -1)
        if self.use_n:
            zf = np.concatenate([zf, (self.n_soil / 100.0)[..., None],
                                 (self.n_up_cum / c.nitrogen.u_total)[..., None]], -1)
        zf = zf * self.valid[..., None]

        pw = self.power
        pr = c.prices
        ff = np.concatenate([
            np.stack([self.t / self.season_len, self.season_len / 150.0,
                      self._row(pw) / 24.0,
                      self.n_sim * self._row(pw) / (24.0 * Z)], -1),
            np.stack([self.power_ahead(k) / 24.0 for k in (1, 2, 3)], -1),
            et0_fc / 8.0,
            np.log1p(rain_fc) / 3.0,
            (self.n_zones / Z)[:, None],
            np.broadcast_to(np.array([pr.water_rs_per_m3 / 5, pr.energy_rs_per_kwh / 7,
                                      pr.dp_rs_per_m3 / 2, pr.maize_rs_per_kg / 24]), (N, 4)),
            np.broadcast_to(np.array([c.forecast_noise, c.obs_noise * 10]), (N, 2)),
        ] + ([np.full((N, 1), pr.urea_rs_per_kg / 5.0)] if self.use_n else []), axis=-1)
        return {
            "zones": zf.astype(np.float32),
            "farm": ff.astype(np.float32),
            "zone_mask": self.valid.astype(np.float32),
            "action_mask": self.action_mask(),
        }

    def _project(self, hours, cap):
        """Trim the largest requests one level at a time until Σ hours <= cap."""
        lvl = np.searchsorted(self.levels, hours - 1e-9)
        excess = hours.sum(1) - cap
        infeasible = np.maximum(excess, 0.0)
        while True:
            over = hours.sum(1) > cap + 1e-9
            if not over.any():
                break
            rows = np.nonzero(over)[0]
            j = np.argmax(hours[rows], axis=1)
            lvl[rows, j] = np.maximum(lvl[rows, j] - 1, 0)
            hours[rows, j] = self.levels[lvl[rows, j]]
        return hours, infeasible

    # ------------------------------------------------------------------ step
    def step(self, action: np.ndarray):
        c, N = self.cfg, self.n
        ar = np.arange(N)
        t = self.t.copy()
        pr = c.prices
        if c.history_days:  # what the agent saw this morning (same as obs["zones"][..., 0])
            dep_seen = np.clip((self.dr / np.maximum(self.taw, 1e-9)).mean(-1)
                               + self.obs_eps[ar, np.minimum(t, c.t_max - 1)], 0, 1.2)

        # 1. Decode + enforce constraints
        action = np.asarray(action, dtype=int).reshape(N, c.z_max)
        h_idx = np.clip(self.hours_index(action), 0, self.kh - 1)
        n_idx = np.clip(self.dose_index(action), 0, self.kn - 1)
        req = self.levels[h_idx] * self.valid
        maxh = self.max_hours_today()
        hours = req.copy()
        bad = hours > maxh + 1e-9
        if bad.any():  # snap invalid (unmasked) requests down to the largest valid level
            ok = self.levels[None, None, :] <= maxh[:, :, None] + 1e-9
            best = self.levels[np.maximum(ok.sum(-1) - 1, 0)]
            hours = np.where(bad, best, hours)
        cap = self.n_sim * self._row(self.power)
        hours, infeasible_h = self._project(hours, cap)
        # Fertigation dose (kg N/ha): delivered only on days the pump runs in that zone
        dose = np.where(hours > 0, self.nlev[n_idx], 0.0) * self.valid

        # 2. Weather + crop for today
        et0 = self.et0[ar, t]
        rain = self.rain[ar, t]
        stage = self.stage[ar, t]
        etc = self.kc[ar, t] * et0
        p = adjusted_p(c.crop.p_base, etc)
        rain_eff = effective_rain(rain, self.max_inf)

        # 3. Root growth, then FAO-56 balance per cell
        taw_new = self.taw_per_m * self.zr[ar, t][:, None, None]
        self.dr = grow_roots(self.dr, self.taw, taw_new, self.subsoil[:, None, None])
        self.taw = taw_new
        gross_mm = self.q * hours / np.maximum(self.area * 10.0, 1e-9)  # (N, Z)
        irr_net = (gross_mm * self.eff)[..., None] * self.unif
        ws = water_balance_step(self.dr, self.taw, p[:, None, None], etc[:, None, None],
                                rain_eff[:, None, None], irr_net)
        self.dr = ws.dr
        stage_c = np.maximum(stage, 0)
        self.eta_stage[ar, :, :, stage_c] += ws.eta

        # 3b. Nitrogen balance per zone (v2 only)
        if self.use_n:
            nprm = c.nitrogen
            water_in = irr_net.mean(-1) + rain_eff[:, None]  # mm entering the zone today
            self.n_soil, n_up, n_leach, n_loss = n_day(
                np, self.n_soil, dose, self.n_share[ar, t][:, None], self.valid,
                ws.dp.mean(-1), water_in, nprm)
            self.n_up_cum += n_up
            self.n_applied += dose

        # 4. Yield loss (additive daily form) per zone
        etc_tot = self.etc_stage[ar, stage_c]
        loss_z = daily_yield_loss(self.ky[ar, t][:, None], etc[:, None],
                                  ws.eta.mean(-1), etc_tot[:, None]) * self.valid
        if self.use_n:
            loss_z = loss_z + n_loss
        self.cum_loss += loss_z

        # 5. Costs (₹)
        value_per_ha = pr.maize_rs_per_kg * self.ym  # ₹/ha at full yield
        water_m3 = (self.q * hours).sum(1)
        energy = (self.kw * hours).sum(1)
        dp_m3 = (ws.dp.mean(-1) * self.area * 10.0).sum(1)
        yield_loss_rs = value_per_ha * (self.area * loss_z).sum(1)
        water_rs = pr.water_rs_per_m3 * water_m3
        energy_rs = pr.energy_rs_per_kwh * energy
        dp_rs = pr.dp_rs_per_m3 * dp_m3
        infeas_rs = pr.infeasible_rs_per_h * infeasible_h
        if self.use_n:
            n_kg = (dose * self.area).sum(1)  # kg N applied
            n_cost_rs = n_kg / UREA_N_FRACTION * pr.urea_rs_per_kg  # priced as urea
            n_leach_kg = (n_leach * self.area).sum(1)
            n_leach_rs = pr.n_leach_rs_per_kg * n_leach_kg
            n_up_kg = (n_up * self.area).sum(1)
        else:
            n_kg = n_cost_rs = n_leach_kg = n_leach_rs = n_up_kg = np.zeros(N)
        reward_rs = -(yield_loss_rs + water_rs + energy_rs + dp_rs + infeas_rs + n_cost_rs + n_leach_rs)

        # 6. Bookkeeping
        tot_area = self.area.sum(1)
        a = self.acc
        a["water_m3"] += water_m3
        a["energy_kwh"] += energy
        a["pump_h"] += hours.sum(1)
        a["dp_m3"] += dp_m3
        a["irr_mm"] += (gross_mm * self.area).sum(1) / tot_area
        a["rain_eff_mm"] += rain_eff
        a["infeasible_h"] += infeasible_h
        a["stress_days_flowering"] += (stage == FLOWERING) & (
            ((ws.ks.mean(-1) < 0.95) & self.valid).any(1))
        a["yield_loss_rs"] += yield_loss_rs
        a["water_rs"] += water_rs
        a["energy_rs"] += energy_rs
        a["dp_rs"] += dp_rs
        a["n_kg"] += n_kg
        a["n_up_kg"] += n_up_kg
        a["n_leach_kg"] += n_leach_kg
        a["n_cost_rs"] += n_cost_rs
        a["n_leach_rs"] += n_leach_rs
        self.last_h = hours
        if c.history_days:
            today = np.stack([dep_seen, hours / 8.0], -1)[:, :, None]  # (N, Z, 1, 2)
            self.hist = np.concatenate([today, self.hist[:, :, :-1]], 2)
        self.t += 1

        # 7. Termination: harvest, or crop failure
        farm_loss = (self.area * self.cum_loss).sum(1) / tot_area
        failed = farm_loss >= c.fail_loss
        harvested = self.t >= self.season_len
        done = failed | harvested

        info = {"hours": hours}
        if done.any():
            # Terminal correction: replace the additive loss with exact FAO-33 multiplicative yield
            rel = relative_yield(self.eta_stage, self.etc_stage[:, None, None, :], c.crop.ky_stage).mean(-1)
            if self.use_n:
                rel = rel * n_rel_factor(self.n_up_cum, c.nitrogen)
            rel = np.where(failed[:, None], 0.0, rel)
            corr = value_per_ha * (self.area * (rel - (1.0 - self.cum_loss))).sum(1)
            reward_rs = np.where(done, reward_rs + corr, reward_rs)
            a["yield_loss_rs"] -= np.where(done, corr, 0.0)
            a["reward_rs"] += reward_rs
            idx = np.nonzero(done)[0]
            info["final"] = self._metrics(idx, rel[idx], failed[idx])
            info["final_idx"] = idx
        else:
            a["reward_rs"] += reward_rs

        reward = reward_rs / (tot_area * 1000.0)  # thousand ₹ per ha
        self.done = done
        if self.autoreset and done.any():
            for i in np.nonzero(done)[0]:
                self._reset_one(i, np.random.default_rng(self._seed_seq.spawn(1)[0]), None)
        return self._obs(), reward.astype(np.float32), done, info

    def _metrics(self, idx, rel_zone, failed):
        area = self.area[idx]
        tot = area.sum(1)
        rel = (area * rel_zone).sum(1) / tot
        yld = rel * self.ym[idx]
        a = {k: v[idx] for k, v in self.acc.items()}
        water_m3_ha = a["water_m3"] / tot
        return {
            "rel_yield": rel,
            "yield_kg_ha": yld,
            "irr_mm": a["irr_mm"],
            "water_m3_ha": water_m3_ha,
            "wp_kg_m3": yld / np.maximum(water_m3_ha, 1e-9),
            "pump_h_ha": a["pump_h"] / tot,
            "energy_kwh_ha": a["energy_kwh"] / tot,
            "dp_mm": a["dp_m3"] / tot / 10.0,
            "dp_frac": a["dp_m3"] / np.maximum(a["water_m3"] + a["rain_eff_mm"] * 10.0 * tot, 1.0),
            "stress_days_flowering": a["stress_days_flowering"],
            "infeasible_h": a["infeasible_h"],
            "return_rs_ha": a["reward_rs"] / tot,
            "profit_rs_ha": (yld * self.cfg.prices.maize_rs_per_kg
                             - (a["water_rs"] + a["energy_rs"] + a["n_cost_rs"]) / tot),
            "n_kg_ha": a["n_kg"] / tot,
            "n_up_kg_ha": a["n_up_kg"] / tot,
            "n_leach_kg_ha": a["n_leach_kg"] / tot,
            "n_cost_rs_ha": a["n_cost_rs"] / tot,
            "n_use_eff": a["n_up_kg"] / np.maximum(a["n_kg"], 1e-9),
            "failed": failed.astype(float),
            "season_idx": self.season_idx[idx].astype(float),
        }


class IrrigationScheduleEnv(gym.Env):
    """Single-farm gymnasium wrapper around ``IrrigationVecEnv``."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig | None = None, bank: WeatherBank | None = None):
        self.cfg = cfg or EnvConfig()
        self.venv = IrrigationVecEnv(1, self.cfg, bank, autoreset=False)
        Z, K, F, S = self.cfg.z_max, self.venv.k, self.venv.f_zone, self.venv.f_farm
        self.observation_space = gym.spaces.Dict({
            "zones": gym.spaces.Box(-np.inf, np.inf, (Z, F), np.float32),
            "farm": gym.spaces.Box(-np.inf, np.inf, (S,), np.float32),
            "zone_mask": gym.spaces.Box(0, 1, (Z,), np.float32),
            "action_mask": gym.spaces.MultiBinary((Z, K)),
        })
        self.action_space = gym.spaces.MultiDiscrete([K] * Z)

    def _single(self, obs):
        o = {k: v[0] for k, v in obs.items()}
        o["action_mask"] = o["action_mask"].astype(np.int8)
        return o

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = int(self.np_random.integers(2**31))
        obs = self.venv.reset(options={"seeds": [s], **(options or {})})
        return self._single(obs), {}

    def step(self, action):
        obs, r, done, info = self.venv.step(np.asarray(action)[None])
        out = {}
        if "final" in info:
            out = {k: float(v[0]) for k, v in info["final"].items()}
        return self._single(obs), float(r[0]), bool(done[0]), False, out
