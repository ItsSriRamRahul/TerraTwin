"""Evaluate PPO against baselines on held-out test seasons.

Rule baselines are tuned on the validation years first (fair comparison), then every
policy runs on the *same* test farms, weather, outages and forecast errors.

    python scripts/evaluate.py --ckpt runs/ppo_v1/best.pt --forecast-noise 1.0
"""

from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from terratwin.agents.ppo import load_policy
from terratwin.agents.scheduler_net import TorchPolicy
from terratwin.baselines.mpc import MPC
from terratwin.baselines.rules import FAO56Checkbook, FarmerFixed, NoIrrigation, SensorThreshold
from terratwin.envs.irrigation import EnvConfig
from terratwin.twin.nitrogen import NParams
from terratwin.eval.rollout import eval_env, run_season, summarise
from terratwin.twin.weather import WeatherBank
from terratwin.device import resolve_device

VAL, TEST = (2015, 2019), (2020, 2024)
COLS = [("return_rs_ha", "net ₹/ha", "{:,.0f}"), ("rel_yield", "rel. yield", "{:.3f}"),
        ("yield_kg_ha", "yield kg/ha", "{:,.0f}"), ("irr_mm", "irrig. mm", "{:.0f}"),
        ("wp_kg_m3", "WP kg/m³", "{:.2f}"), ("pump_h_ha", "pump-h/ha", "{:.0f}"),
        ("dp_frac", "DP frac", "{:.3f}"), ("stress_days_flowering", "stress d @flower", "{:.1f}"),
        ("failed", "fail", "{:.2f}"),
        ("n_kg_ha", "N applied kg/ha", "{:.0f}"), ("n_leach_kg_ha", "N leached kg/ha", "{:.1f}")]


def ckpt_uses_nitrogen(path) -> bool:
    """True if the checkpoint's run (``config.json`` next to it) was trained with nitrogen."""
    cfg_path = Path(path).parent / "config.json"
    if not cfg_path.exists():
        return False
    return bool(json.loads(cfg_path.read_text()).get("base_env", {}).get("nitrogen"))


def tune(make, grid, cfg, bank, seeds):
    env, opt = eval_env(EnvConfig(**{**cfg, "years": VAL}), bank, seeds, seed=999)
    best = max(grid, key=lambda g: summarise(run_season(make(*g), env, opt))["return_rs_ha"])
    return make(*best), best


def table(rows):
    head = "| policy | " + " | ".join(c[1] for c in COLS) + " |"
    sep = "|---|" + "---:|" * len(COLS)
    lines = [head, sep]
    for name, s in rows:
        cells = ["–" if k == "wp_kg_m3" and s["irr_mm"] < 1 else f.format(s[k]) for k, _, f in COLS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--forecast-noise", type=float, default=0.0)
    ap.add_argument("--sites", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=4, help="farm seeds per test season")
    ap.add_argument("--no-mpc", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--nitrogen", action="store_true",
                    help="evaluate with v2 nitrogen fertigation (set automatically if a checkpoint was trained with it)")
    ap.add_argument("--manifest", default=None,
                    help="frozen test manifest (configs/eval/test_manifest.yaml); sets sites, farm seeds and seed base")
    args = ap.parse_args()

    seed_base, expect_n = 12345, None
    if args.manifest:
        man = yaml.safe_load(Path(args.manifest).read_text())
        assert tuple(man["years"]) == TEST, "manifest years must match TEST"
        args.sites, args.seeds = man["sites"], man["n_farm_seeds"]
        seed_base, expect_n = man["farm_seed_base"], man["farm_seasons"]

    # The action space depends on nitrogen (v1: hours only, v2: hours x N dose), so every policy
    # must be evaluated in the environment it was trained in.
    ck_nitro = {p: ckpt_uses_nitrogen(p) for p in args.ckpt}
    use_n = args.nitrogen or any(ck_nitro.values())
    if any(v != use_n for v in ck_nitro.values()):
        raise SystemExit(f"checkpoints disagree on nitrogen: {ck_nitro}; evaluate them separately")

    bank = WeatherBank.load()
    base = {"forecast_noise": args.forecast_noise, "sites": args.sites,
            "nitrogen": NParams() if use_n else None}
    t0 = time.time()

    fao, fao_g = tune(FAO56Checkbook, [(f,) for f in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8)], base, bank, 2)
    thr, thr_g = tune(SensorThreshold, list(itertools.product((0.15, 0.25, 0.35, 0.45, 0.55), (2.0, 3.0, 4.0, 6.0, 8.0))),
                      base, bank, 2)
    print(f"tuned on {VAL}: fao56 trigger={fao_g}, threshold(thr, h)={thr_g}  ({time.time() - t0:.0f}s)")

    policies = [NoIrrigation(), FarmerFixed(), fao, thr]
    if not args.no_mpc:
        policies += [MPC(), MPC(oracle=True)]
    device = str(resolve_device("auto"))
    for p in args.ckpt:
        net, ck = load_policy(p, device)
        policies.append(TorchPolicy(net, device, name=f"ppo:{Path(p).parent.name}/{Path(p).stem}"))

    env, opt = eval_env(EnvConfig(**{**base, "years": TEST}), bank, args.seeds, seed=seed_base)
    if expect_n is not None:
        assert env.n == expect_n, f"manifest says {expect_n} farm-seasons, got {env.n}"
    rows, raw = [], {}
    for pol in policies:
        t1 = time.time()
        m = run_season(pol, env, opt)
        raw[pol.name] = {k: v.tolist() for k, v in m.items()}
        rows.append((pol.name, summarise(m)))
        print(f"  {pol.name:28s} done ({time.time() - t1:.0f}s)", flush=True)

    title = (f"Test seasons {TEST[0]}-{TEST[1]} · sites: {args.sites or 'all'} · forecast_noise={args.forecast_noise}"
             f" · {env.n} farm-seasons")
    md = f"### {title}\n\n{table(rows)}\n"
    print("\n" + md)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(raw))


if __name__ == "__main__":
    main()
