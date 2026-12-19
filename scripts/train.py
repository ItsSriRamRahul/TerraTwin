"""Train the PPO scheduler.

    python scripts/train.py --config configs/train/ppo_v1.yaml --run runs/ppo_v1
    python scripts/train.py --config configs/train/ppo_v1.yaml --run runs/smoke --scale 0.02
"""

from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")

import argparse
from pathlib import Path

import yaml

from terratwin.agents.grpo import GRPOConfig, train_grpo
from terratwin.agents.ppo import PPOConfig, Stage, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all stage step budgets")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--profile", action="store_true",
                    help="time each phase, sync the accelerator, sample nvidia-smi (CUDA)")
    ap.add_argument("--gpu-rate", type=float, default=None, help="cost per device-hour for cost.json")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/resume.pt (PPO)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if "grpo" in cfg:  # GRPO: whole-season groups (plan §1.4)
        gc = GRPOConfig(**cfg["grpo"])
        if args.device:
            gc.device = args.device
        if args.seed is not None:
            gc.seed = args.seed
        stages = [Stage(s["name"], int(s["steps"] * args.scale), s.get("env", {})) for s in cfg["stages"]]
        train_grpo(stages, gc, Path(args.run), cfg.get("base_env", {}))
        return
    pc = PPOConfig(**cfg.get("ppo", {}))
    if args.device:
        pc.device = args.device
    if args.seed is not None:
        pc.seed = args.seed
    if args.profile:
        pc.profile = True
    if args.gpu_rate is not None:
        pc.gpu_rate_per_hour = args.gpu_rate
    stages = [Stage(s["name"], int(s["steps"] * args.scale), s.get("env", {})) for s in cfg["stages"]]
    train(stages, pc, Path(args.run), cfg.get("base_env", {}), resume=args.resume)


if __name__ == "__main__":
    main()
