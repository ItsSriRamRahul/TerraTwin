"""GRPO for the irrigation scheduler (Phase 3 plan §1.4, whole-season groups "(a)").

Each iteration: ``n_groups`` farms are each replicated ``group_size`` times. Replicas share the
same weather season, outages, forecast errors and farm structure (common random numbers), so
their only difference is the actions they sample. Every replica plays one full season; its
return R_i is the season's net ₹/ha. Advantage A_i = (R_i − mean_g) / (std_g + ε) within its
group, applied to every step of that season. Loss = clipped ratio objective + β·KL(π‖π_ref)
(k3 estimator) − c_ent·H. No critic and no GAE.

Limits (see the plan): whole-season credit only; groups with zero variance give no gradient;
the group mean is a per-farm baseline, so it helps only when replicas really share their draws.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..device import enable_fast_matmul, resolve_device
from ..envs.irrigation import EnvConfig, IrrigationVecEnv
from ..envs.irrigation_torch import STATE, TorchIrrigationVecEnv
from ..twin.weather import WeatherBank
from .ppo import Stage, evaluate_policy, make_env_cfg
from .scheduler_net import build_net


@dataclass
class GRPOConfig:
    algo: str = "grpo"  # recorded in config.json; ppo.py handles algo "ppo"
    n_groups: int = 128  # distinct farm-seasons per iteration
    group_size: int = 4  # G replicas per farm-season (C6: start at 4)
    lr: float = 3e-4
    lr_final_frac: float = 0.1
    update_epochs: int = 2
    num_minibatches: int = 4
    clip_coef: float = 0.2
    kl_coef: float = 0.02  # β, to the frozen reference policy (the initial policy)
    ent_coef: float = 0.005
    max_grad_norm: float = 0.5
    hidden: int = 128
    seed: int = 1
    device: str = "auto"
    pool_size: int = 4000
    eval_every: int = 10  # iterations
    eval_farm_seeds: int = 2
    patience: int = 0  # evals without a stage-best gain before a stage stops; 0 = off


def group_advantages(R: torch.Tensor, G: int, eps: float = 1e-6):
    """R: (n_groups·G,) season returns, replicas contiguous per group.

    Returns (A, zero_var): A has the same shape as R, sums to zero inside each group, and is
    zero for groups whose returns are all equal (no signal; no update from them)."""
    Rg = R.view(-1, G)
    mean = Rg.mean(1, keepdim=True)
    std = Rg.std(1, unbiased=False, keepdim=True)
    zero_var = std.squeeze(1) < 1e-9 * (mean.abs().squeeze(1) + 1.0)
    A = (Rg - mean) / (std + eps)
    A = torch.where(zero_var[:, None], torch.zeros_like(A), A)
    return A.reshape(-1), zero_var


def k3_kl(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Unbiased, non-negative estimator of KL(π‖π_ref) per sample (GRPO paper, k3)."""
    d = ref_logp - logp
    return d.exp() - d - 1.0


def share_group_draws(env: TorchIrrigationVecEnv, G: int) -> None:
    """Make every replica copy the state of the first farm in its group (after a reset).

    All randomness of a season is drawn at reset (farm pool index, season, sowing offset,
    power cuts, forecast and observation errors, initial depletion), so copying the reset
    state makes the replicas identical until their actions differ."""
    src = (torch.arange(env.n, device=env.dev) // G) * G
    for name in STATE:
        x = getattr(env, name)
        x.copy_(x[src])


def _rollout(env, net, G):
    """Reset, share each group's season draws, then play every season out.

    Returns (obs stacked over steps, actions, old log-probs, alive mask (T', N), returns R (N,))."""
    N, T = env.n, env.cfg.t_max
    env.reset()
    share_group_draws(env, G)
    obs = env._obs()  # observation after the copy (reset() built it before sharing)
    keys = list(obs.keys())
    obs_buf = {k: [] for k in keys}
    act_buf, lp_buf, alive_buf = [], [], []
    alive = torch.ones(N, dtype=torch.bool, device=env.dev)
    R = torch.zeros(N, device=env.dev)
    for _ in range(T):
        if not alive.any():
            break
        with torch.no_grad():
            a, lp, _, _ = net.act(obs)
        for k in keys:
            obs_buf[k].append(obs[k])
        act_buf.append(a)
        lp_buf.append(lp)
        alive_buf.append(alive.clone())
        obs, _, done, info = env.step(a)
        if "final" in info:
            newly = info["final_mask"] & alive
            R = torch.where(newly, info["final"]["return_rs_ha"], R)
        alive = alive & ~done
    if alive.any():
        raise RuntimeError("some seasons did not finish within t_max; check EnvConfig.t_max")
    stacked = {k: torch.stack(v) for k, v in obs_buf.items()}  # (T', N, ...)
    return stacked, torch.stack(act_buf), torch.stack(lp_buf), torch.stack(alive_buf), R


def train_grpo(stages: list[Stage], gc: GRPOConfig, run_dir: Path, base_env: dict | None = None,
               val_years=(2015, 2019)):
    from torch.utils.tensorboard import SummaryWriter

    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(gc.device)
    enable_fast_matmul(device)
    print(f"GRPO on {device}: {gc.n_groups} farm-seasons × G={gc.group_size}", flush=True)
    torch.manual_seed(gc.seed)
    np.random.seed(gc.seed)
    bank = WeatherBank.load()
    writer = SummaryWriter(str(run_dir))
    (run_dir / "config.json").write_text(json.dumps(
        {"grpo": asdict(gc), "stages": [asdict(s) for s in stages], "base_env": base_env or {}}, indent=2))

    probe = IrrigationVecEnv(1, make_env_cfg(base_env or {}), bank)
    net = build_net("mlp", f_zone=probe.f_zone, f_farm=probe.f_farm, k=probe.k, hidden=gc.hidden).to(device)
    ref = copy.deepcopy(net).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=gc.lr, eps=1e-5)
    N = gc.n_groups * gc.group_size
    total_steps = sum(s.steps for s in stages)
    t_start = time.time()
    gstep, it, best = 0, 0, -np.inf
    stage_log, zero_fracs, kls = [], [], []
    n_evals = 0

    for stage in stages:
        env_opts = {**(base_env or {}), **stage.env}
        cfg = make_env_cfg(env_opts)
        val_cfg = make_env_cfg({**env_opts, "years": list(val_years)})
        env = TorchIrrigationVecEnv(N, cfg, bank, device=device, seed=gc.seed + it, pool_size=gc.pool_size,
                                    autoreset=False)
        print(f"== stage {stage.name}: {stage.steps:,} steps, env={env_opts}", flush=True)
        stage_start, stage_end = gstep, gstep + stage.steps
        stage_best, stage_best_step, stall, stopped_early = -np.inf, gstep, 0, False

        while gstep < stage_end:
            frac = gstep / total_steps
            for g in opt.param_groups:
                g["lr"] = gc.lr * (1 - frac * (1 - gc.lr_final_frac))
            obs_b, acts, old_lp, alive, R = _rollout(env, net, gc.group_size)
            A_env, zero_var = group_advantages(R, gc.group_size)
            zero_fracs.append(float(zero_var.float().mean()))
            Tp = acts.shape[0]
            A = A_env[None].expand(Tp, N)

            m = alive.reshape(-1)
            idx_all = m.nonzero().squeeze(1)
            flat_obs = {k: v.reshape((Tp * N,) + v.shape[2:])[idx_all] for k, v in obs_b.items()}
            flat_a = acts.reshape(Tp * N, -1)[idx_all]
            flat_lp = old_lp.reshape(-1)[idx_all]
            flat_A = A.reshape(-1)[idx_all]
            with torch.no_grad():
                ref_lp = ref.act(flat_obs, flat_a)[1]
            n = idx_all.numel()
            mb = max(1, n // gc.num_minibatches)
            for _ in range(gc.update_epochs):
                perm = torch.randperm(n, device=device)
                for st in range(0, n, mb):
                    j = perm[st: st + mb]
                    _, nlp, ent, _ = net.act({k: v[j] for k, v in flat_obs.items()}, flat_a[j])
                    ratio = (nlp - flat_lp[j]).exp()
                    a_ = flat_A[j]
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - gc.clip_coef, 1 + gc.clip_coef)).mean()
                    kl = k3_kl(nlp, ref_lp[j]).mean()
                    loss = pg + gc.kl_coef * kl - gc.ent_coef * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), gc.max_grad_norm)
                    opt.step()
            kls.append(float(kl))
            gstep += n
            it += 1
            ret = float(R.mean())
            writer.add_scalar("train/return_rs_ha", ret, gstep)
            writer.add_scalar("train/zero_var_frac", zero_fracs[-1], gstep)
            writer.add_scalar("train/kl", kls[-1], gstep)
            if it % 1 == 0:
                print(f"[{stage.name}] it {it:>5} | steps {gstep:>11,} | mean ₹/ha {ret:>9.0f} | "
                      f"zero-var {zero_fracs[-1]:.2f} | kl {kls[-1]:.4f}", flush=True)

            if it % gc.eval_every == 0 or gstep >= stage_end:
                mv = evaluate_policy(net, val_cfg, bank, device, gc.eval_farm_seeds)
                n_evals += 1
                for k2, v2 in mv.items():
                    writer.add_scalar(f"val/{k2}", v2, gstep)
                print(f"   val: ret/ha {mv['return_rs_ha']:.0f} | yield {mv['rel_yield']:.3f} | "
                      f"water {mv['water_m3_ha']:.0f} | wp {mv['wp_kg_m3']:.2f}", flush=True)
                if mv["return_rs_ha"] > stage_best:
                    stage_best, stage_best_step, stall = mv["return_rs_ha"], gstep, 0
                else:
                    stall += 1
                if gc.patience and stall >= gc.patience and gstep < stage_end:
                    print(f"   early stop: no validation gain in {stall} evals", flush=True)
                    stage_end, stopped_early = gstep, True
                ckpt = {"net": net.state_dict(), "dims": (probe.f_zone, probe.f_farm, probe.k),
                        "arch": {"arch": "mlp", "hidden": gc.hidden}, "stage": stage.name, "step": gstep,
                        "val": mv}
                torch.save(ckpt, run_dir / "last.pt")
                if stage is stages[-1] and mv["return_rs_ha"] > best:
                    best = mv["return_rs_ha"]
                    torch.save(ckpt, run_dir / "best.pt")
                if gstep >= stage_end:
                    torch.save(ckpt, run_dir / f"stage_{stage.name}.pt")
        stage_log.append({"stage": stage.name, "budget_steps": stage.steps, "steps_run": gstep - stage_start,
                          "stopped_early": stopped_early,
                          "best_val_return_rs_ha": None if stage_best == -np.inf else float(stage_best),
                          "best_val_step": int(stage_best_step)})

    wall = time.time() - t_start
    writer.close()
    accel = device.type in ("cuda", "mps")
    cost = {
        "algo": "grpo", "device": str(device), "wall_clock_s": round(wall, 2),
        "gpu_hours": round(wall / 3600 if accel else 0.0, 4), "env_steps": gstep, "updates": it,
        "val_evals": n_evals, "stages": stage_log,
        "zero_var_frac_mean": float(np.mean(zero_fracs)) if zero_fracs else None,
        "kl_last": kls[-1] if kls else None,
    }
    (run_dir / "cost.json").write_text(json.dumps(cost, indent=2))
    print(f"done: {it} iterations, {gstep/1e6:.2f}M transitions, {wall/60:.1f} min", flush=True)
    return net
