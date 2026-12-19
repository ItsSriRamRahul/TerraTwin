"""Plot one farm-season under several policies: per-zone depletion, Ks and pump schedule.

    python scripts/visualise.py --ckpt runs/ppo_v1/best.pt --season 0 --seed 7 --out runs/eval/season.png
"""

from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from terratwin.agents.ppo import load_policy
from terratwin.agents.scheduler_net import TorchPolicy
from terratwin.baselines.mpc import MPC
from terratwin.baselines.rules import FAO56Checkbook
from terratwin.envs.irrigation import EnvConfig, IrrigationVecEnv
from terratwin.twin.weather import WeatherBank
from terratwin.device import resolve_device


def trace(policy, env, opts):
    obs = env.reset(options=opts)
    if hasattr(policy, "reset"):
        policy.reset(env)
    z = env.n_zones[0]
    dep, hours, rain, final = [], [], [], None
    for _ in range(env.season_len[0]):
        dep.append((env.dr / env.taw)[0, :z].mean(-1))
        rain.append(env.rain[0, env.t[0]])
        obs, _, done, info = env.step(policy(obs, env))
        hours.append(info["hours"][0, :z])
        if done[0]:
            final = {k: float(v[0]) for k, v in info["final"].items()}
            break
    return np.array(dep), np.array(hours), np.array(rain), final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--season", type=int, default=0, help="index into test seasons")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--forecast-noise", type=float, default=0.0)
    ap.add_argument("--out", default="runs/eval/season.png")
    args = ap.parse_args()

    bank = WeatherBank.load()
    cfg = EnvConfig(years=(2020, 2024), sites=["karimnagar"], forecast_noise=args.forecast_noise)
    env = IrrigationVecEnv(1, cfg, bank, autoreset=False)
    opts = {"seeds": [args.seed], "season_idx": [args.season]}
    pols = [FAO56Checkbook(0.5), MPC()]
    if args.ckpt:
        dev = str(resolve_device("auto"))
        net, _ = load_policy(args.ckpt, dev)
        pols.append(TorchPolicy(net, dev))

    fig, axes = plt.subplots(len(pols), 2, figsize=(14, 3.2 * len(pols)), squeeze=False)
    for row, pol in zip(axes, pols):
        dep, hrs, rain, fin = trace(pol, env, opts)
        p = env.cfg.crop.p_base
        row[0].plot(dep)
        row[0].axhline(p, ls="--", c="k", lw=0.8, label="RAW (p)")
        row[0].bar(np.arange(len(rain)), np.minimum(rain, 40) / 40, color="tab:blue", alpha=0.25, label="rain (scaled)")
        row[0].set_ylim(0, 1)
        row[0].set_ylabel("depletion Dr/TAW")
        row[0].set_title(f"{pol.name}: yield {fin['rel_yield']:.3f}, water {fin['water_m3_ha']:.0f} m³/ha, "
                         f"WP {fin['wp_kg_m3']:.2f}, net ₹{fin['return_rs_ha']:,.0f}/ha", fontsize=9)
        row[1].imshow(hrs.T, aspect="auto", cmap="Blues", vmin=0, vmax=8, interpolation="nearest")
        row[1].set_ylabel("zone")
        row[1].set_title("pump hours / day", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("day after sowing")
    y = bank.subset(cfg.years, cfg.sites).year[args.season]
    fig.suptitle(f"Karimnagar rabi {y}-{y + 1}, farm seed {args.seed}, {env.n_zones[0]} zones")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


if __name__ == "__main__":
    main()
