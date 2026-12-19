"""GPU twin + env: the same dynamics as ``IrrigationVecEnv``, in PyTorch.

Used for training at scale (thousands of farms stepped in parallel on the GPU).
``IrrigationVecEnv`` (NumPy) stays the reference implementation and the evaluation env;
``tests/test_torch_env.py`` checks that both produce the same steps from the same state.

Differences from the NumPy env (by design):
* Farm structure (zone map → per-zone cells, pumps, areas) comes from a pre-sampled
  pool built on the CPU with ``sample_farm``; everything that varies per episode
  (season, sowing date, crop stretch, Kc, Ym, initial state, power cuts, forecast and
  observation noise) is sampled on the GPU at reset.
* float32 instead of float64.
* Observations, rewards and dones are returned as tensors on ``device``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import torch

from ..twin.nitrogen import UREA_N_FRACTION, n_day, n_rel_factor
from ..twin.params import sample_farm
from ..twin.params import POWER_PROFILES
from ..twin.weather import WeatherBank, cache_dir
from .irrigation import FLOWERING, N_STAGES, EnvConfig, n_farm_features, n_zone_features


STATE = [  # attributes copied by ``load_state_from`` (for equivalence tests)
    "t", "season_len", "kc", "zr", "ky", "ky_ahead", "stage", "et0", "rain", "power", "power_exp", "hist",
    "fc_et0_mult", "fc_rain_mult", "fc_rain_miss", "fc_rain_false", "obs_eps", "etc_stage",
    "valid", "area", "q", "hmax", "kw", "eff", "last_h", "cum_loss", "taw_per_m", "unif",
    "dr", "taw", "eta_stage", "ym", "max_inf", "subsoil", "n_sim", "n_zones",
    "n_soil", "n_up_cum", "n_applied", "n_share",
]


class TorchIrrigationVecEnv:
    def __init__(self, num_envs: int, cfg: EnvConfig | None = None, bank: WeatherBank | None = None,
                 device: str | torch.device = "cuda", seed: int = 0, pool_size: int = 20000,
                 autoreset: bool = True):
        self.cfg = cfg or EnvConfig()
        self.autoreset = autoreset  # False: finished farms stay finished (GRPO episode batches)
        self.n = num_envs
        self.dev = torch.device(device)
        self.dt = torch.float32
        full = bank or WeatherBank.load()
        sub = full.subset(self.cfg.years, self.cfg.sites)
        self.bank_rain = self._t(sub.rain)
        self.bank_et0 = self._t(sub.et0)
        self.n_seasons = sub.n
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.levels = self._t(self.cfg.hours_levels)
        self.kh = len(self.cfg.hours_levels)
        self.use_n = self.cfg.nitrogen is not None
        self.nlev = self._t(self.cfg.nitrogen.levels if self.use_n else [0.0])
        self.kn = len(self.nlev)
        self.k = self.kh * self.kn  # joint action index = hours_idx * kn + n_idx
        self.f_zone = n_zone_features(self.cfg)
        self.f_farm = n_farm_features(self.cfg)
        c = self.cfg.crop
        self._stage_days = self._t(c.stage_days)
        self._ky_bounds = self._t(c.ky_stage_end_frac)
        self._ky_stage = self._t(c.ky_stage)
        prof = [POWER_PROFILES[p] for p in self.cfg.farm.power_profiles]
        self._power_prof = self._t(prof)  # (n_profiles, 4)
        pr = self.cfg.prices
        self._weights = self._t([pr.water_rs_per_m3 / 5, pr.energy_rs_per_kwh / 7,
                                 pr.dp_rs_per_m3 / 2, pr.maize_rs_per_kg / 24])
        self._build_pool(pool_size, seed)
        self._alloc()

    # ------------------------------------------------------------------ utils
    def _t(self, x, dtype=None):
        # torch.tensor copies; as_tensor can alias a NumPy array on CPU, so a later
        # NumPy step would silently change this env's state.
        return torch.tensor(np.asarray(x), dtype=dtype or self.dt, device=self.dev)

    def _u(self, lo_hi, shape):
        lo, hi = lo_hi
        return torch.rand(shape, generator=self.gen, device=self.dev) * (hi - lo) + lo

    def _randn(self, shape):
        return torch.randn(shape, generator=self.gen, device=self.dev)

    def _rand(self, shape):
        return torch.rand(shape, generator=self.gen, device=self.dev)

    def _randint(self, lo, hi, shape):
        return torch.randint(lo, hi, shape, generator=self.gen, device=self.dev)

    # ------------------------------------------------------------------ setup
    def _build_pool(self, size: int, seed: int):
        arrs = self._load_or_sample_pool(size, seed)
        self.pool = {k: self._t(v, torch.bool if v.dtype == bool else None) for k, v in arrs.items()
                     if k not in ("n_sim", "n_zones")}
        self.pool["n_sim"] = self._t(arrs["n_sim"], torch.long)
        self.pool["n_zones"] = self._t(arrs["n_zones"], torch.long)
        self.pool_size = size

    def _load_or_sample_pool(self, size: int, seed: int) -> dict[str, np.ndarray]:
        """Farm structures are sampled on the CPU (slow Python loop), so the pool is cached
        per (farm ranges, zones, cells, seed, size). Same inputs give the same pool."""
        c = self.cfg
        key_src = json.dumps({"farm": asdict(c.farm), "n_zones": c.n_zones, "z": c.z_max,
                              "cells": c.cells_per_zone, "seed": seed, "size": size,
                              "v": "pool-1"}, sort_keys=True, default=str)
        key = hashlib.sha256(key_src.encode()).hexdigest()[:16]
        path = cache_dir() / "farm_pools" / f"farms_{seed}_{size}_{key}.npz"
        if path.exists():
            with np.load(path) as z:
                return {k: z[k] for k in z.files}
        arrs = self._sample_pool(size, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrs)
        return arrs

    def _sample_pool(self, size: int, seed: int) -> dict[str, np.ndarray]:
        c = self.cfg
        Z, C = c.z_max, c.cells_per_zone
        rng = np.random.default_rng(seed + 7919)
        valid = np.zeros((size, Z), bool)
        zone = {k: np.zeros((size, Z)) for k in ("area", "q", "hmax", "kw", "eff")}
        taw = np.ones((size, Z, C))
        unif = np.ones((size, Z, C))
        n_sim = np.zeros(size, int)
        n_zones = np.zeros(size, int)
        for i in range(size):
            f = sample_farm(rng, c.farm, C, n_zones=c.n_zones)
            z = f.n_zones
            valid[i, :z] = True
            for k, v in (("area", f.area_ha), ("q", f.pump_q), ("hmax", f.pump_max_h),
                         ("kw", f.pump_kw), ("eff", f.efficiency)):
                zone[k][i, :z] = v
            taw[i, :z] = f.taw_per_m
            unif[i, :z] = f.uniformity
            n_sim[i], n_zones[i] = f.max_simultaneous, z
        return {**zone, "valid": valid, "taw_per_m": taw, "unif": unif,
                "n_sim": n_sim, "n_zones": n_zones}

    def _alloc(self):
        c = self.cfg
        N, Z, C, T, F = self.n, c.z_max, c.cells_per_zone, c.t_max, c.forecast_days
        z = lambda *s: torch.zeros(s, dtype=self.dt, device=self.dev)  # noqa: E731
        L = torch.long
        self.t = torch.zeros(N, dtype=L, device=self.dev)
        self.season_len = torch.ones(N, dtype=L, device=self.dev)
        self.kc, self.zr, self.ky, self.ky_ahead = z(N, T), z(N, T), z(N, T), z(N, T)
        self.stage = torch.full((N, T), -1, dtype=L, device=self.dev)
        self.et0, self.rain, self.power = z(N, T + F), z(N, T + F), z(N, T + F)
        self.power_exp = z(N)
        self.fc_et0_mult, self.fc_rain_mult = z(N, T, F) + 1, z(N, T, F) + 1
        self.fc_rain_miss = torch.zeros((N, T, F), dtype=torch.bool, device=self.dev)
        self.fc_rain_false = z(N, T, F)
        self.obs_eps = z(N, T, Z)
        self.etc_stage = z(N, N_STAGES)
        self.valid = torch.zeros((N, Z), dtype=torch.bool, device=self.dev)
        self.area, self.q, self.hmax, self.kw, self.eff = z(N, Z), z(N, Z), z(N, Z), z(N, Z), z(N, Z)
        self.last_h, self.cum_loss = z(N, Z), z(N, Z)
        self.hist = z(N, Z, self.cfg.history_days, 2)
        self.taw_per_m, self.unif = z(N, Z, C) + 1, z(N, Z, C) + 1
        self.dr, self.taw = z(N, Z, C), z(N, Z, C) + 1
        self.eta_stage = z(N, Z, C, N_STAGES)
        self.ym, self.max_inf, self.subsoil = z(N), z(N), z(N)
        self.n_sim = torch.ones(N, dtype=L, device=self.dev)
        self.n_zones = torch.ones(N, dtype=L, device=self.dev)
        self.acc = {k: z(N) for k in (
            "water_m3", "energy_kwh", "pump_h", "dp_m3", "irr_mm", "rain_eff_mm", "reward_rs",
            "stress_days_flowering", "infeasible_h", "yield_loss_rs", "water_rs", "energy_rs", "dp_rs",
            "n_kg", "n_up_kg", "n_leach_kg", "n_cost_rs", "n_leach_rs")}
        self.n_soil, self.n_up_cum, self.n_applied = z(N, Z), z(N, Z), z(N, Z)
        self.n_share = z(N, T)
        self.arN = torch.arange(N, device=self.dev)

    def _crop_curves(self, stretch, kc_mid):
        c, T = self.cfg.crop, self.cfg.t_max
        lens = torch.round(stretch[:, None] * self._stage_days[None])
        ends = torch.cumsum(lens, 1)
        season_len = ends[:, 3].long()
        d = torch.arange(T, device=self.dev, dtype=self.dt)[None]
        e1, e2, e3, e4 = (ends[:, i : i + 1] for i in range(4))
        km = kc_mid[:, None]
        kc = torch.where(d < e1, torch.full_like(d.expand_as(km.expand(-1, T)), c.kc_ini),
             torch.where(d < e2, c.kc_ini + (km - c.kc_ini) * (d - e1) / (e2 - e1),
             torch.where(d < e3, km.expand(-1, T), km + (c.kc_end - km) * (d - e3) / (e4 - e3))))
        zr = torch.where(d < e2, c.zr_ini + (c.zr_max - c.zr_ini) * d / e2,
                         torch.full_like(kc, c.zr_max))
        frac = (d / season_len[:, None]).contiguous()
        stage = torch.bucketize(frac, self._ky_bounds, right=True).clamp(max=N_STAGES - 1)
        alive = d < season_len[:, None]
        stage = torch.where(alive, stage, torch.full_like(stage, -1))
        ky = torch.where(alive, self._ky_stage[stage.clamp(min=0)], torch.zeros_like(kc))
        kc = torch.where(alive, kc, torch.zeros_like(kc))
        return season_len, kc, zr, ky, stage

    def _reset_idx(self, idx: torch.Tensor):
        k = idx.numel()
        if k == 0:
            return
        c, fr = self.cfg, self.cfg.farm
        Z, T, F = c.z_max, c.t_max, c.forecast_days

        fi = self._randint(0, self.pool_size, (k,))
        for name in ("valid", "area", "q", "hmax", "kw", "eff", "taw_per_m", "unif", "n_sim", "n_zones"):
            getattr(self, name)[idx] = self.pool[name][fi]

        stretch = self._u(fr.season_stretch, (k,))
        kc_mid = self._u(fr.kc_mid, (k,))
        sl, kc, zr, ky, stage = self._crop_curves(stretch, kc_mid)
        self.season_len[idx], self.kc[idx], self.zr[idx], self.ky[idx], self.stage[idx] = sl, kc, zr, ky, stage
        ahead = ky.clone()
        for s in range(1, 14):
            ahead[:, :-s] = torch.maximum(ahead[:, :-s], ky[:, s:])
        self.ky_ahead[idx] = ahead

        season = self._randint(0, self.n_seasons, (k,))
        off = self._randint(fr.sowing_offset_days[0], fr.sowing_offset_days[1] + 1, (k,))
        win = off[:, None] + torch.arange(T + F, device=self.dev)[None]
        et0 = self.bank_et0[season[:, None], win]
        self.et0[idx], self.rain[idx] = et0, self.bank_rain[season[:, None], win]
        etc = kc * et0[:, :T]
        oh = torch.nn.functional.one_hot(stage.clamp(min=0), N_STAGES) * (stage >= 0)[..., None]
        self.etc_stage[idx] = (etc[..., None] * oh).sum(1)
        in_season = torch.arange(T, device=self.dev)[None] < sl[:, None]
        etc_season = torch.where(in_season, etc, torch.zeros_like(etc)).sum(1, keepdim=True)
        self.n_share[idx] = torch.where(in_season, etc, torch.zeros_like(etc)) / etc_season.clamp(min=1e-9)

        prof = self._power_prof[self._randint(0, len(self._power_prof), (k,))]  # (k, 4)
        cut = torch.where(self._rand((k, T + F)) < prof[:, 1:2],
                          prof[:, 2:3] + self._rand((k, T + F)) * (prof[:, 3:4] - prof[:, 2:3]), 0.0)
        self.power[idx] = (prof[:, 0:1] - cut).clamp(min=0.0)
        self.power_exp[idx] = prof[:, 0] - prof[:, 1] * 0.5 * (prof[:, 2] + prof[:, 3])

        nz = c.forecast_noise
        lead = torch.arange(F, device=self.dev, dtype=self.dt)[None, None]
        self.fc_et0_mult[idx] = 1.0 + nz * 0.08 * torch.sqrt(lead + 1) * self._randn((k, T, F))
        self.fc_rain_mult[idx] = torch.exp(nz * 0.6 * self._randn((k, T, F)))
        self.fc_rain_miss[idx] = self._rand((k, T, F)) < nz * 0.04 * (lead + 1)
        false = -6.0 * torch.log(self._rand((k, T, F)).clamp(min=1e-12))  # Exp(mean 6)
        self.fc_rain_false[idx] = torch.where(self._rand((k, T, F)) < nz * 0.03, false, 0.0)
        self.obs_eps[idx] = c.obs_noise * self._randn((k, T, Z))

        self.taw[idx] = self.taw_per_m[idx] * zr[:, 0, None, None]
        self.dr[idx] = self._u(fr.init_depletion_frac, (k,))[:, None, None] * self.taw[idx]
        self.eta_stage[idx] = 0.0
        self.last_h[idx] = 0.0
        self.hist[idx] = 0.0
        self.cum_loss[idx] = 0.0
        self.n_soil[idx] = (self.cfg.nitrogen.init_n if self.use_n else 0.0) * self.valid[idx].to(self.dt)
        self.n_up_cum[idx] = 0.0
        self.n_applied[idx] = 0.0
        self.ym[idx] = self._u(fr.ym_kg_ha, (k,))
        self.max_inf[idx] = self._u(fr.max_infiltration_mm, (k,))
        self.subsoil[idx] = self._u(fr.subsoil_depletion_frac, (k,))
        self.t[idx] = 0
        for v in self.acc.values():
            v[idx] = 0.0

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.gen.manual_seed(seed)
        self._reset_idx(self.arN)
        return self._obs()

    def load_state_from(self, np_env):
        """Copy the full state of a NumPy ``IrrigationVecEnv`` (same N and config)."""
        for name in STATE:
            v = getattr(np_env, name)
            cur = getattr(self, name)
            setattr(self, name, torch.tensor(np.asarray(v), device=self.dev, dtype=cur.dtype))  # copy, see _t
        for k in self.acc:
            self.acc[k] = self._t(np_env.acc[k])

    # ------------------------------------------------------------------ helpers
    def _row(self, a, offset=0):
        idx = (self.t + offset).clamp(max=a.shape[1] - 1)
        return a[self.arN, idx]

    def forecast(self):
        F = self.cfg.forecast_days
        tt = self.t.clamp(max=self.cfg.t_max - 1)
        idx = self.t[:, None] + torch.arange(F, device=self.dev)[None]
        et0_true = torch.gather(self.et0, 1, idx)
        rain_true = torch.gather(self.rain, 1, idx)
        et0_fc = (et0_true * self.fc_et0_mult[self.arN, tt]).clamp(min=0.0)
        rain_fc = torch.where(self.fc_rain_miss[self.arN, tt], 0.0, rain_true * self.fc_rain_mult[self.arN, tt])
        return et0_fc, rain_fc + self.fc_rain_false[self.arN, tt]

    def power_ahead(self, k: int):
        """(N,) power hours the agent can expect on day t+k (see ``EnvConfig.power_info``)."""
        if k == 0 or self.cfg.power_info == "oracle":
            return self._row(self.power, k)
        if self.cfg.power_info == "schedule":
            return self.power_exp.clone()
        raise ValueError(f"unknown power_info {self.cfg.power_info!r}")

    def max_hours_today(self):
        p = self._row(self.power)[:, None]
        return torch.where(self.valid, torch.minimum(self.hmax, p), 0.0)

    def action_mask(self):
        hok = self.levels[None, None, :] <= self.max_hours_today()[:, :, None] + 1e-6  # (N, Z, kh)
        if self.kn == 1:
            return hok
        m = torch.zeros(hok.shape[:2] + (self.kh, self.kn), dtype=torch.bool, device=self.dev)
        m[..., 0] = hok
        m[..., 1:, 1:] = hok[..., 1:, None]  # a N dose needs a pump run (hours > 0)
        return m.reshape(hok.shape[:2] + (self.k,))

    def mm_per_hour(self):
        return torch.where(self.valid, self.q * self.eff / (self.area * 10.0).clamp(min=1e-9), 0.0)

    @staticmethod
    def _adjusted_p(p_base, etc):
        return (p_base + 0.04 * (5.0 - etc)).clamp(0.1, 0.8)

    def _obs(self):
        c, N, Z = self.cfg, self.n, self.cfg.z_max
        tt = self.t.clamp(max=c.t_max - 1)
        ar = self.arN
        et0_fc, rain_fc = self.forecast()
        kc_t = self.kc[ar, tt]
        p = self._adjusted_p(c.crop.p_base, kc_t * et0_fc[:, 0])
        dep = self.dr / self.taw.clamp(min=1e-9)
        dep_mean = dep.mean(-1) + self.obs_eps[ar, tt]
        dep_p90 = dep_mean + 1.28 * dep.std(-1, unbiased=False)
        taw_mean = self.taw.mean(-1)
        mmh = self.mm_per_hour()
        bz = lambda x: x[:, None].expand(N, Z)  # noqa: E731
        zf = torch.stack([
            dep_mean.clamp(0, 1.2), dep_p90.clamp(0, 1.2), bz(p), taw_mean / 200.0, bz(kc_t),
            bz(self.zr[ar, tt] / c.crop.zr_max), bz(self.ky[ar, tt] / 1.5), bz(self.ky_ahead[ar, tt] / 1.5),
            self.area, mmh / 2.0, self.hmax / 8.0, self.last_h / 8.0, self.cum_loss,
            (dep_mean.clamp(0, 1) * taw_mean / mmh.clamp(min=1e-3) / 8.0).clamp(0, 3),
            self.valid.to(self.dt),
        ], -1)
        if c.history_days:
            zf = torch.cat([zf, self.hist.reshape(N, Z, -1)], -1)
        if self.use_n:
            zf = torch.cat([zf, (self.n_soil / 100.0)[..., None],
                            (self.n_up_cum / c.nitrogen.u_total)[..., None]], -1)
        zf = zf * self.valid[..., None]
        pw = self.power
        pr = c.prices
        ff = torch.cat([
            torch.stack([self.t / self.season_len, self.season_len / 150.0, self._row(pw) / 24.0,
                         self.n_sim * self._row(pw) / (24.0 * Z)], -1),
            torch.stack([self.power_ahead(k) / 24.0 for k in (1, 2, 3)], -1),
            et0_fc / 8.0,
            torch.log1p(rain_fc) / 3.0,
            (self.n_zones / Z)[:, None],
            self._weights[None].expand(N, 4),
            self._t([c.forecast_noise, c.obs_noise * 10])[None].expand(N, 2),
        ] + ([self._t([pr.urea_rs_per_kg / 5.0])[None].expand(N, 1)] if self.use_n else []), -1).to(self.dt)
        return {"zones": zf, "farm": ff, "zone_mask": self.valid.to(self.dt), "action_mask": self.action_mask()}

    def _project(self, hours, cap):
        lvl = torch.searchsorted(self.levels, (hours - 1e-6).contiguous())
        infeasible = (hours.sum(1) - cap).clamp(min=0.0)
        for _ in range(self.cfg.z_max * self.kh):
            over = hours.sum(1) > cap + 1e-6
            if not bool(over.any()):
                break
            j = hours.argmax(1)
            cur = lvl[self.arN, j]
            new = torch.where(over, (cur - 1).clamp(min=0), cur)
            lvl[self.arN, j] = new
            hours[self.arN, j] = self.levels[new]
        return hours, infeasible

    # ------------------------------------------------------------------ step
    def step(self, action: torch.Tensor):
        c, pr, ar = self.cfg, self.cfg.prices, self.arN
        t = self.t.clone()
        if c.history_days:
            dep_seen = ((self.dr / self.taw.clamp(min=1e-9)).mean(-1)
                        + self.obs_eps[ar, t.clamp(max=c.t_max - 1)]).clamp(0, 1.2)
        action = torch.as_tensor(action, device=self.dev).long().reshape(self.n, c.z_max)
        h_idx = (action // self.kn).clamp(0, self.kh - 1)
        n_idx = (action % self.kn).clamp(0, self.kn - 1)

        req = self.levels[h_idx] * self.valid
        maxh = self.max_hours_today()
        ok = self.levels[None, None, :] <= maxh[:, :, None] + 1e-6
        best = self.levels[(ok.sum(-1) - 1).clamp(min=0)]
        hours = torch.where(req > maxh + 1e-6, best, req)
        cap = self.n_sim * self._row(self.power)
        hours, infeasible_h = self._project(hours, cap)
        dose = torch.where(hours > 0, self.nlev[n_idx], torch.zeros_like(hours)) * self.valid

        et0, rain, stage = self.et0[ar, t], self.rain[ar, t], self.stage[ar, t]
        etc = self.kc[ar, t] * et0
        p = self._adjusted_p(c.crop.p_base, etc)
        rain_eff = torch.minimum(rain, self.max_inf)

        taw_new = self.taw_per_m * self.zr[ar, t][:, None, None]
        self.dr = self.dr + (taw_new - self.taw).clamp(min=0.0) * self.subsoil[:, None, None]
        self.taw = taw_new
        gross_mm = self.q * hours / (self.area * 10.0).clamp(min=1e-9)
        irr_net = (gross_mm * self.eff)[..., None] * self.unif

        # FAO-56 balance (see twin/water_balance.py)
        taw, dr, pp = self.taw, self.dr, p[:, None, None]
        ks = torch.where(dr <= pp * taw, 1.0, (taw - dr) / ((1.0 - pp) * taw).clamp(min=1e-9)).clamp(0.0, 1.0)
        eta = ks * etc[:, None, None]
        dr_new = dr - rain_eff[:, None, None] - irr_net + eta
        dp = (-dr_new).clamp(min=0.0)
        self.dr = torch.minimum(dr_new.clamp(min=0.0), taw)
        stage_c = stage.clamp(min=0)
        oh = torch.nn.functional.one_hot(stage_c, N_STAGES).to(self.dt)
        self.eta_stage = self.eta_stage + eta[..., None] * oh[:, None, None, :]

        if self.use_n:
            water_in = irr_net.mean(-1) + rain_eff[:, None]
            self.n_soil, n_up, n_leach, n_loss = n_day(
                torch, self.n_soil, dose, self.n_share[ar, t][:, None], self.valid.to(self.dt),
                dp.mean(-1), water_in, c.nitrogen)
            self.n_up_cum = self.n_up_cum + n_up
            self.n_applied = self.n_applied + dose

        etc_tot = self.etc_stage[ar, stage_c]
        loss_z = (self.ky[ar, t][:, None] * (etc[:, None] - eta.mean(-1))
                  / etc_tot[:, None].clamp(min=1e-9)) * self.valid
        if self.use_n:
            loss_z = loss_z + n_loss
        self.cum_loss = self.cum_loss + loss_z

        value_per_ha = pr.maize_rs_per_kg * self.ym
        water_m3 = (self.q * hours).sum(1)
        energy = (self.kw * hours).sum(1)
        dp_m3 = (dp.mean(-1) * self.area * 10.0).sum(1)
        yield_loss_rs = value_per_ha * (self.area * loss_z).sum(1)
        water_rs = pr.water_rs_per_m3 * water_m3
        energy_rs = pr.energy_rs_per_kwh * energy
        dp_rs = pr.dp_rs_per_m3 * dp_m3
        if self.use_n:
            n_kg = (dose * self.area).sum(1)
            n_cost_rs = n_kg / UREA_N_FRACTION * pr.urea_rs_per_kg
            n_leach_kg = (n_leach * self.area).sum(1)
            n_leach_rs = pr.n_leach_rs_per_kg * n_leach_kg
            n_up_kg = (n_up * self.area).sum(1)
        else:
            n_kg = n_cost_rs = n_leach_kg = n_leach_rs = n_up_kg = torch.zeros_like(water_m3)
        reward_rs = -(yield_loss_rs + water_rs + energy_rs + dp_rs + pr.infeasible_rs_per_h * infeasible_h
                      + n_cost_rs + n_leach_rs)

        tot_area = self.area.sum(1)
        a = self.acc
        a["water_m3"] += water_m3
        a["energy_kwh"] += energy
        a["pump_h"] += hours.sum(1)
        a["dp_m3"] += dp_m3
        a["irr_mm"] += (gross_mm * self.area).sum(1) / tot_area
        a["rain_eff_mm"] += rain_eff
        a["infeasible_h"] += infeasible_h
        a["stress_days_flowering"] += ((stage == FLOWERING) & ((ks.mean(-1) < 0.95) & self.valid).any(1)).to(self.dt)
        a["yield_loss_rs"] += yield_loss_rs
        a["water_rs"] += water_rs
        a["energy_rs"] += energy_rs
        a["dp_rs"] += dp_rs
        a["n_kg"] += n_kg
        a["n_up_kg"] += n_up_kg
        a["n_leach_kg"] += n_leach_kg
        a["n_cost_rs"] += n_cost_rs
        a["n_leach_rs"] += n_leach_rs
        self.last_h = hours.clone()  # clone: reset of finished farms must not alter info['hours']
        if c.history_days:
            today = torch.stack([dep_seen, hours / 8.0], -1)[:, :, None]
            self.hist = torch.cat([today, self.hist[:, :, :-1]], 2)
        self.t = self.t + 1

        farm_loss = (self.area * self.cum_loss).sum(1) / tot_area
        failed = farm_loss >= c.fail_loss
        done = failed | (self.t >= self.season_len)

        info = {"hours": hours}
        if bool(done.any()):
            ky = self._ky_stage
            ratio = torch.where(self.etc_stage[:, None, None] > 0,
                                self.eta_stage / self.etc_stage[:, None, None].clamp(min=1e-9), 1.0)
            rel = (1.0 - ky * (1.0 - ratio)).clamp(0.0, 1.0).prod(-1).mean(-1)
            if self.use_n:
                rel = rel * n_rel_factor(self.n_up_cum, c.nitrogen)
            rel = torch.where(failed[:, None], 0.0, rel)
            corr = value_per_ha * (self.area * (rel - (1.0 - self.cum_loss))).sum(1)
            reward_rs = torch.where(done, reward_rs + corr, reward_rs)
            a["yield_loss_rs"] -= torch.where(done, corr, 0.0)
            a["reward_rs"] += reward_rs
            info["final"] = self._metrics(rel, failed)
            info["final_mask"] = done
            if self.autoreset:
                self._reset_idx(done.nonzero().squeeze(1))
        else:
            a["reward_rs"] += reward_rs
        reward = reward_rs / (tot_area * 1000.0)
        return self._obs(), reward, done, info

    def _metrics(self, rel_zone, failed):
        a, area = self.acc, self.area
        tot = area.sum(1)
        rel = (area * rel_zone).sum(1) / tot
        yld = rel * self.ym
        wm3 = a["water_m3"] / tot
        return {
            "rel_yield": rel, "yield_kg_ha": yld, "irr_mm": a["irr_mm"].clone(), "water_m3_ha": wm3,
            "wp_kg_m3": yld / wm3.clamp(min=1e-9), "pump_h_ha": a["pump_h"] / tot,
            "energy_kwh_ha": a["energy_kwh"] / tot, "dp_mm": a["dp_m3"] / tot / 10.0,
            "dp_frac": a["dp_m3"] / (a["water_m3"] + a["rain_eff_mm"] * 10.0 * tot).clamp(min=1.0),
            "stress_days_flowering": a["stress_days_flowering"].clone(), "infeasible_h": a["infeasible_h"].clone(),
            "return_rs_ha": a["reward_rs"] / tot,
            "profit_rs_ha": yld * self.cfg.prices.maize_rs_per_kg - (a["water_rs"] + a["energy_rs"] + a["n_cost_rs"]) / tot,
            "n_kg_ha": a["n_kg"] / tot, "n_up_kg_ha": a["n_up_kg"] / tot,
            "n_leach_kg_ha": a["n_leach_kg"] / tot, "n_cost_rs_ha": a["n_cost_rs"] / tot,
            "n_use_eff": a["n_up_kg"] / a["n_kg"].clamp(min=1e-9),
            "failed": failed.to(self.dt),
        }
