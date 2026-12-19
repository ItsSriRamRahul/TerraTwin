"""Time the PPO update (the epochs × minibatch forward/backward) under different efficiency settings.

    python scripts/bench_update.py                       # default grid on the auto device
    python scripts/bench_update.py --device cpu --no-compile

Only the update is timed, on random observations of the real shapes (cost depends on shapes,
not values). Environment stepping is measured by ``train.py --profile`` (cost.json phase times).
Each row: seconds per update and samples per second, averaged over ``--updates`` after warm-up.
"""

from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")

import argparse
import itertools
import time

import torch
from torch import nn

from terratwin.agents.ppo import _amp_ctx
from terratwin.agents.scheduler_net import build_net
from terratwin.device import enable_fast_matmul, resolve_device
from terratwin.envs.irrigation import EnvConfig, IrrigationVecEnv
from terratwin.twin.weather import WeatherBank


def make_batch(dev, B, Z, K, f_zone, f_farm):
    g = torch.Generator(device="cpu").manual_seed(0)
    obs = {
        "zones": torch.randn(B, Z, f_zone, generator=g).to(dev),
        "farm": torch.randn(B, f_farm, generator=g).to(dev),
        "zone_mask": torch.ones(B, Z, device=dev),
        "action_mask": torch.ones(B, Z, K, dtype=torch.bool, device=dev),
    }
    actions = torch.randint(0, K, (B, Z), generator=g).to(dev)
    logp = torch.randn(B, generator=g).to(dev)
    adv = torch.randn(B, generator=g).to(dev)
    ret = torch.randn(B, generator=g).to(dev)
    val = torch.randn(B, generator=g).to(dev)
    return obs, actions, logp, adv, ret, val


def time_update(dev, B, mb_count, amp, compile_, updates, epochs, clip=0.2, Z=8, K=7, arch="mlp", hidden=128):
    probe = IrrigationVecEnv(1, EnvConfig(), WeatherBank.load(), seed=0)
    net = build_net(arch, f_zone=probe.f_zone, f_farm=probe.f_farm, k=probe.k, hidden=hidden).to(dev)
    if compile_:
        net.forward = torch.compile(net.forward)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)
    amp_fn = _amp_ctx(amp, dev)
    obs, actions, logp, adv, ret, val = make_batch(dev, B, Z, K, probe.f_zone, probe.f_farm)
    mb = B // mb_count

    def one_update():
        for _ in range(epochs):
            perm = torch.randperm(B, device=dev)
            for st in range(0, B, mb):
                idx = perm[st: st + mb]
                with amp_fn():
                    _, nlp, ent, nv = net.act({k: v[idx] for k, v in obs.items()}, actions[idx])
                ratio = (nlp - logp[idx]).exp()
                a_ = adv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - clip, 1 + clip)).mean()
                vl = 0.5 * ((nv - ret[idx]) ** 2).mean()
                loss = pg - 0.005 * ent.mean() + 0.5 * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    one_update()  # warm-up (and compile, if enabled)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(dev.type, lambda: None)
    sync()
    t0 = time.perf_counter()
    for _ in range(updates):
        one_update()
    sync()
    return (time.perf_counter() - t0) / updates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=32768, help="samples per update (num_envs x num_steps)")
    ap.add_argument("--minibatches", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--amp", nargs="+", default=["off", "bf16"])
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--updates", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()

    dev = resolve_device(args.device)
    enable_fast_matmul(dev)
    compiles = [False] if args.no_compile else [False, True]
    print(f"device {dev} | batch {args.batch:,} | epochs {args.epochs}\n")
    print("| minibatches | amp | compile | s / update | samples / s |")
    print("|---:|---|---|---:|---:|")
    for mbc, amp, comp in itertools.product(args.minibatches, args.amp, compiles):
        try:
            t = time_update(dev, args.batch, mbc, amp, comp, args.updates, args.epochs)
            print(f"| {mbc} | {amp} | {'on' if comp else 'off'} | {t:.2f} | {args.batch * args.epochs / t:,.0f} |",
                  flush=True)
        except Exception as e:  # report and keep going: some combinations are unsupported on MPS
            print(f"| {mbc} | {amp} | {'on' if comp else 'off'} | error: {type(e).__name__}: {str(e)[:80]} | |",
                  flush=True)


if __name__ == "__main__":
    main()
