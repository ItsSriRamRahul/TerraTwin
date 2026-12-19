"""Per-stage validation summary from a finished run (Phase 3 C5: curriculum budget).

    python scripts/stage_curves.py runs/ppo_v1_gpu

For each curriculum stage: the budget, the steps it actually ran, its best validation return,
and the first step at which validation reached within 1 % of that best. If that step is far
before the end of the stage's budget, the budget can be cut (C5).
"""

from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAG = "val/return_rs_ha"
TOL = 0.01  # 1 % of the stage's best value


def val_curve(run: Path):
    acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
    acc.Reload()
    if TAG not in acc.Tags()["scalars"]:
        raise SystemExit(f"no {TAG} in {run}")
    return [(e.step, e.value) for e in acc.Scalars(TAG)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    cfg = json.loads((args.run / "config.json").read_text())
    curve = val_curve(args.run)
    stage_names = [s["name"] for s in cfg["stages"]]
    budgets = [int(s["steps"]) for s in cfg["stages"]]  # already scaled by --scale at training time
    stages_json = args.run / "cost.json"
    ran = {}
    if stages_json.exists():
        for s in json.loads(stages_json.read_text()).get("stages", []):
            ran[s["stage"]] = s

    rows = []
    start = 0  # global step where the current stage begins (stages can stop early)
    for name, budget in zip(stage_names, budgets):
        run_steps = ran.get(name, {}).get("steps_run", budget)
        lo, hi = start, start + run_steps
        start = hi
        pts = [(st, v) for st, v in curve if lo < st <= hi]
        if not pts:
            rows.append((name, budget, run_steps, None, None))
            continue
        best = max(v for _, v in pts)
        thresh = best - TOL * abs(best)
        first = next(st for st, v in pts if v >= thresh)
        rows.append((name, budget, run_steps, best, first - lo))

    print("| stage | budget steps | steps run | best val ₹/ha | steps to within 1 % of best | budget used to plateau |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, budget, run_steps, best, first_in_stage in rows:
        if best is None:
            print(f"| {name} | {budget:,} | {run_steps:,} | – | – | – |")
            continue
        print(f"| {name} | {budget:,} | {run_steps:,} | {best:,.0f} | {first_in_stage:,} | "
              f"{first_in_stage / budget:.0%} |")


if __name__ == "__main__":
    main()
