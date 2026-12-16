"""Time one MPC replan (all farms, all days of planning) for the NumPy and torch planners.

    python scripts/bench_mpc.py                   # numpy on CPU, torch on the auto device and CPU
    python scripts/bench_mpc.py --farms 64 256 1024 --days 5

Farms come from the GPU twin's sampler (same farm distribution as training) at the test
years, so the work per call matches evaluation. Times are per replan call (one day for
every farm), averaged over ``--days`` days after one warm-up day.
"""

from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")

import argparse
import time

import numpy as np
import torch

from terratwin.baselines.mpc import MPC
from terratwin.baselines.mpc_torch import TorchMPC
from terratwin.device import resolve_device
from terratwin.envs.irrigation import EnvConfig, IrrigationVecEnv
from terratwin.envs.irrigation_torch import TorchIrrigationVecEnv
from terratwin.twin.weather import WeatherBank


def time_numpy(n, bank, cfg, days):
    env = IrrigationVecEnv(n, cfg, bank, seed=1, autoreset=False)
    obs = env.reset()
    mpc = MPC(seed=1)
    mpc(obs, env)  # warm-up day
    dt = []
    for _ in range(days):
        t0 = time.perf_counter()
        a = mpc(obs, env)
        dt.append(time.perf_counter() - t0)
        obs, _, _, _ = env.step(a)
    return float(np.mean(dt))


def time_torch(n, bank, cfg, days, device):
    env = TorchIrrigationVecEnv(n, cfg, bank, device=device, seed=1, pool_size=max(256, n))
    obs = env.reset()
    mpc = TorchMPC(device=device, seed=1)
    mpc(obs, env)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device, lambda: None)
    sync()
    dt = []
    for _ in range(days):
        sync()
        t0 = time.perf_counter()
        a = mpc(obs, env)
        sync()
        dt.append(time.perf_counter() - t0)
        obs, _, _, _ = env.step(a)
    return float(np.mean(dt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farms", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--numpy-max", type=int, default=256, help="skip the slow NumPy run above this")
    args = ap.parse_args()

    bank = WeatherBank.load()
    cfg = EnvConfig(years=(2020, 2024), forecast_noise=1.0)
    auto = str(resolve_device("auto"))
    devices = [auto] if auto == "cpu" else [auto, "cpu"]

    print(f"| farms | numpy CPU (s/replan) | " + " | ".join(f"torch {d} (s/replan)" for d in devices)
          + " | speed-up vs numpy (best torch) |")
    print("|---:|---:|" + "---:|" * len(devices) + "---:|")
    for n in args.farms:
        t_np = time_numpy(n, bank, cfg, args.days) if n <= args.numpy_max else None
        ts = {d: time_torch(n, bank, cfg, args.days, d) for d in devices}
        best = min(ts.values())
        cells = [f"{t_np:.3f}" if t_np is not None else "–"] + [f"{ts[d]:.4f}" for d in devices]
        speed = f"{t_np / best:.1f}×" if t_np is not None else "–"
        print(f"| {n} | " + " | ".join(cells) + f" | {speed} |", flush=True)


if __name__ == "__main__":
    main()
