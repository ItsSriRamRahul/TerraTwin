"""Run a policy for one season on a fixed, reproducible set of farms."""

from __future__ import annotations

import numpy as np

from ..envs.irrigation import EnvConfig, IrrigationVecEnv
from ..twin.weather import WeatherBank


def eval_env(cfg: EnvConfig, bank: WeatherBank, n_farm_seeds: int, seed: int = 12345) -> tuple[IrrigationVecEnv, dict]:
    """One env per (season, farm seed). Same seeds → same farms, weather, outages and
    forecast errors for every policy (common random numbers)."""
    sub = bank.subset(cfg.years, cfg.sites)
    n = sub.n * n_farm_seeds
    env = IrrigationVecEnv(n, cfg, bank, autoreset=False)
    seasons = np.tile(np.arange(sub.n), n_farm_seeds)
    seeds = seed + np.arange(n)
    return env, {"seeds": seeds, "season_idx": seasons}


def run_season(policy, env: IrrigationVecEnv, options: dict) -> dict[str, np.ndarray]:
    obs = env.reset(options=options)
    if hasattr(policy, "reset"):
        policy.reset(env)
    finished = np.zeros(env.n, bool)
    out: dict[str, np.ndarray] = {}
    for _ in range(env.cfg.t_max):
        act = policy(obs, env)
        obs, _, done, info = env.step(act)
        if "final" in info:
            new = ~finished[info["final_idx"]]
            for k, v in info["final"].items():
                out.setdefault(k, np.full(env.n, np.nan))
                out[k][info["final_idx"][new]] = v[new]
            finished[info["final_idx"]] = True
        if finished.all():
            break
        # keep finished farms idle
        env.t = np.where(finished, np.minimum(env.t, env.season_len - 1), env.t)
    assert finished.all(), "some farms did not finish"
    return out


def summarise(m: dict[str, np.ndarray]) -> dict[str, float]:
    keys = ["rel_yield", "yield_kg_ha", "irr_mm", "water_m3_ha", "wp_kg_m3", "pump_h_ha",
            "dp_frac", "stress_days_flowering", "return_rs_ha", "profit_rs_ha", "failed",
            "n_kg_ha", "n_leach_kg_ha"]  # N metrics are 0 for v1 (water-only) runs
    return {k: float(np.mean(m[k])) for k in keys}
