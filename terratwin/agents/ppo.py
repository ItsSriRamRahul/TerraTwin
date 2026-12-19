"""CleanRL-style PPO for the vectorised irrigation env (masked MultiDiscrete actions).

One training "stage" = one env config + a step budget. ``train`` runs a list of stages
(the curriculum) with the same network, optimiser and reward normaliser.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..device import enable_fast_matmul, resolve_device
from ..envs.irrigation import EnvConfig, IrrigationVecEnv
from ..twin.nitrogen import NParams
from ..envs.irrigation_torch import TorchIrrigationVecEnv
from ..eval.rollout import eval_env, run_season, summarise
from ..twin.weather import WeatherBank
from .scheduler_net import TorchPolicy, build_net, to_torch


@dataclass
class PPOConfig:
    num_envs: int = 256
    num_steps: int = 128
    gamma: float = 0.995
    gae_lambda: float = 0.95
    lr: float = 3e-4
    lr_final_frac: float = 0.1
    update_epochs: int = 4
    num_minibatches: int = 8
    clip_coef: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    arch: str = "mlp"  # "mlp" = pooled-context net, "attn" = self-attention across zones
    n_layers: int = 2  # attn only
    n_heads: int = 4  # attn only
    n_kv_heads: int | None = None  # attn only; None = n_heads (MHA), fewer = GQA
    seed: int = 1
    device: str = "auto"  # auto = cuda, then mps (Apple), then cpu
    engine: str = "torch"  # "torch" = GPU twin, "numpy" = CPU reference twin
    pool_size: int = 20000  # pre-sampled farm structures for the GPU twin
    eval_every: int = 20  # updates
    log_every: int = 1  # updates
    eval_farm_seeds: int = 2
    profile: bool = False  # sync the accelerator around each phase and sample nvidia-smi (CUDA only)
    gpu_rate_per_hour: float = 0.0  # cost per device-hour, set per machine; 0 = cost not estimated
    amp: str = "off"  # "bf16" = autocast the policy forward/backward (C1); env state and losses stay fp32
    compile: bool = False  # torch.compile the policy forward (C2); measure before enabling
    patience: int = 0  # stop a stage after this many validation evals with no gain; 0 = off (C4)


@dataclass
class Stage:
    name: str
    steps: int
    env: dict = field(default_factory=dict)


def _sync_fn(device: torch.device):
    if device.type == "cuda":
        return torch.cuda.synchronize
    if device.type == "mps":
        return torch.mps.synchronize
    return lambda: None


def _amp_ctx(mode: str, device: torch.device):
    """Factory for the autocast context used around the policy network."""
    if mode == "off":
        return nullcontext
    if mode == "bf16":
        return lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    raise ValueError(f"unknown amp mode {mode!r}; use off or bf16")


class Profiler:
    """Wall-clock per phase. When enabled, the accelerator is synchronised before each
    read, so asynchronous GPU/MPS work is charged to the phase that launched it.
    When disabled it adds no synchronisation (timings are then only approximate)."""

    def __init__(self, enabled: bool, device: torch.device):
        self.enabled = enabled
        self.sync = _sync_fn(device) if enabled else (lambda: None)
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self._t0: dict[str, float] = {}

    def start(self, name: str):
        self.sync()
        self._t0[name] = time.perf_counter()

    def stop(self, name: str):
        self.sync()
        dt = time.perf_counter() - self._t0.pop(name)
        self.seconds[name] = self.seconds.get(name, 0.0) + dt
        self.calls[name] = self.calls.get(name, 0) + 1


def start_gpu_sampler(run_dir: Path, device: torch.device):
    """Log GPU utilisation every 5 s to runs/<name>/gpu_util.csv. CUDA only:
    nvidia-smi has no equivalent for Apple MPS. Returns (process, file) or None."""
    if device.type != "cuda" or shutil.which("nvidia-smi") is None:
        return None
    f = open(run_dir / "gpu_util.csv", "w")
    cmd = ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
           "--format=csv", "-l", "5"]
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.DEVNULL), f


def stop_gpu_sampler(sampler) -> float | None:
    """Stop the sampler and return mean GPU utilisation in percent, if any was logged."""
    if sampler is None:
        return None
    proc, f = sampler
    proc.terminate()
    proc.wait()
    f.close()
    vals = []
    for line in Path(f.name).read_text().splitlines()[1:]:
        try:
            vals.append(float(line.split(",")[1].strip().rstrip("%")))
        except (IndexError, ValueError):
            continue
    return float(np.mean(vals)) if vals else None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5, cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class RewardScaler:
    """Scale rewards by the running std of the discounted return (as in CleanRL/SB3).
    Works on torch tensors and keeps its statistics on the same device."""

    def __init__(self, n, gamma, device):
        # float64 is unsupported on MPS; float32 is accurate enough for running stats here.
        dt = torch.float32 if torch.device(device).type == "mps" else torch.float64
        self.dt = dt
        self.ret = torch.zeros(n, dtype=dt, device=device)
        self.mean = torch.zeros((), dtype=dt, device=device)
        self.var = torch.ones((), dtype=dt, device=device)
        self.count = 1e-4
        self.gamma = gamma

    def __call__(self, r, done):
        self.ret = self.ret * self.gamma + r.to(self.dt)
        bm, bv, bc = self.ret.mean(), self.ret.var(unbiased=False), self.ret.numel()
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d**2 * self.count * bc / tot) / tot
        self.count = tot
        self.ret = torch.where(done, 0.0, self.ret)
        return (r.to(self.dt) / torch.sqrt(self.var + 1e-8)).float()


class NumpyEnvAdapter:
    """Give the CPU reference env the same tensor API as ``TorchIrrigationVecEnv``."""

    def __init__(self, env: IrrigationVecEnv, device):
        self.env, self.dev = env, device
        self.n, self.k, self.f_zone, self.f_farm = env.n, env.k, env.f_zone, env.f_farm

    def reset(self):
        return to_torch(self.env.reset(), self.dev)

    def step(self, a):
        obs, r, d, info = self.env.step(a.cpu().numpy())
        out = {}
        if "final" in info:
            idx = info["final_idx"]
            mask = np.zeros(self.n, bool)
            mask[idx] = True
            fin = {}
            for k, v in info["final"].items():
                full = np.zeros(self.n, np.float32)
                full[idx] = v
                fin[k] = torch.as_tensor(full, device=self.dev)
            out = {"final": fin, "final_mask": torch.as_tensor(mask, device=self.dev)}
        return (to_torch(obs, self.dev), torch.as_tensor(r, device=self.dev),
                torch.as_tensor(d, device=self.dev), out)


def make_env_cfg(base: dict) -> EnvConfig:
    cfg = EnvConfig()
    for k, v in base.items():
        if not hasattr(cfg, k):
            raise KeyError(f"unknown env option {k}")
        if k == "nitrogen":  # YAML: true (defaults), a dict of NParams fields, or false/null (v1)
            v = NParams(**v) if isinstance(v, dict) else (NParams() if v is True else None)
        setattr(cfg, k, tuple(v) if isinstance(v, list) and k == "years" else v)
    return cfg


def evaluate_policy(net, env_cfg: EnvConfig, bank, device, farm_seeds=2):
    env, opt = eval_env(env_cfg, bank, farm_seeds)
    return summarise(run_season(TorchPolicy(net, device), env, opt))


def train(stages: list[Stage], pc: PPOConfig, run_dir: Path, base_env: dict | None = None,
          val_years=(2015, 2019), resume: bool = False):
    """Train the curriculum. ``resume=True`` continues from ``run_dir/resume.pt`` (written at every
    validation eval): the network, optimiser, reward scaler, stage and step counters are restored.
    The current stage's environment is rebuilt, so its in-flight episodes restart (C15)."""
    from torch.utils.tensorboard import SummaryWriter

    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(pc.device)
    enable_fast_matmul(device)
    print(f"training on {device}", flush=True)
    torch.manual_seed(pc.seed)
    np.random.seed(pc.seed)
    bank = WeatherBank.load()
    writer = SummaryWriter(str(run_dir))
    (run_dir / "config.json").write_text(json.dumps(
        {"ppo": asdict(pc), "stages": [asdict(s) for s in stages], "base_env": base_env or {}}, indent=2))

    probe = IrrigationVecEnv(1, make_env_cfg(base_env or {}), bank)
    arch = {"arch": pc.arch, "hidden": pc.hidden}
    if pc.arch == "attn":
        arch.update(n_layers=pc.n_layers, n_heads=pc.n_heads, n_kv_heads=pc.n_kv_heads)
    net = build_net(f_zone=probe.f_zone, f_farm=probe.f_farm, k=probe.k, **arch).to(device)
    print(f"policy: {arch} | {sum(p.numel() for p in net.parameters()):,} params", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=pc.lr, eps=1e-5)
    total_steps = sum(s.steps for s in stages)
    batch = pc.num_envs * pc.num_steps
    mb = batch // pc.num_minibatches
    scaler = RewardScaler(pc.num_envs, pc.gamma, device)
    prof = Profiler(pc.profile, device)
    sampler = start_gpu_sampler(run_dir, device) if pc.profile else None
    n_evals = 0
    stage_log: list[dict] = []
    amp = _amp_ctx(pc.amp, device)
    if pc.compile:
        net.forward = torch.compile(net.forward)

    rpath = run_dir / "resume.pt"
    prog = {"si": 0, "gstep": 0, "update": 0, "best": -np.inf, "stage_log": [], "stage": None,
            "stage_start": None, "stage_end": None, "stage_best": -np.inf, "stage_best_step": 0, "stall": 0}
    if resume and rpath.exists():
        r = torch.load(rpath, map_location=device, weights_only=False)
        net.load_state_dict(r["net"])
        opt.load_state_dict(r["opt"])
        for k2, v2 in r["scaler"].items():
            setattr(scaler, k2, v2.to(device) if torch.is_tensor(v2) else v2)
        torch.set_rng_state(r["rng"].cpu())
        prog = r["progress"]
        print(f"resumed: stage {prog['si']} ({prog['stage']}) at step {prog['gstep']:,}", flush=True)
    gstep, update, best = prog["gstep"], prog["update"], prog["best"]
    stage_log = list(prog["stage_log"])
    t_start = time.time()
    for si, stage in enumerate(stages):
        if si < prog["si"]:
            continue
        env_opts = {**(base_env or {}), **stage.env}
        cfg = make_env_cfg(env_opts)
        if pc.engine == "torch":
            env = TorchIrrigationVecEnv(pc.num_envs, cfg, bank, device=device, seed=pc.seed + update,
                                        pool_size=pc.pool_size)
        else:
            env = NumpyEnvAdapter(IrrigationVecEnv(pc.num_envs, cfg, bank, seed=pc.seed + update), device)
        val_cfg = make_env_cfg({**env_opts, "years": list(val_years)})
        obs = env.reset()
        Z, K = cfg.z_max, env.k
        print(f"== stage {stage.name}: {stage.steps:,} steps, env={env_opts}")

        buf = {
            "zones": torch.zeros((pc.num_steps, pc.num_envs, Z, env.f_zone), device=device),
            "farm": torch.zeros((pc.num_steps, pc.num_envs, env.f_farm), device=device),
            "zone_mask": torch.zeros((pc.num_steps, pc.num_envs, Z), device=device),
            "action_mask": torch.zeros((pc.num_steps, pc.num_envs, Z, K), dtype=torch.bool, device=device),
        }
        actions = torch.zeros((pc.num_steps, pc.num_envs, Z), dtype=torch.long, device=device)
        logps, rewards, dones, values = (torch.zeros((pc.num_steps, pc.num_envs), device=device) for _ in range(4))
        ep_sum: dict[str, torch.Tensor] = {}
        ep_n = torch.zeros((), device=device)
        if si == prog["si"] and prog["stage"] == stage.name and prog["stage_end"] is not None:
            stage_start, stage_end = prog["stage_start"], prog["stage_end"]
            stage_best, stage_best_step = prog["stage_best"], prog["stage_best_step"]
            stall, stopped_early = prog["stall"], False
        else:
            stage_start = gstep
            stage_end = gstep + stage.steps
            stage_best, stage_best_step, stall, stopped_early = -np.inf, gstep, 0, False

        while gstep < stage_end:
            frac = gstep / total_steps
            for g in opt.param_groups:
                g["lr"] = pc.lr * (1 - frac * (1 - pc.lr_final_frac))

            for s in range(pc.num_steps):
                for k in buf:
                    buf[k][s] = obs[k]
                prof.start("policy_act")
                with torch.no_grad(), amp():
                    a, lp, _, v = net.act(obs)
                prof.stop("policy_act")
                actions[s], logps[s], values[s] = a, lp, v
                prof.start("env_step")
                obs, r, done, info = env.step(a)
                prof.stop("env_step")
                rewards[s] = scaler(r, done)
                dones[s] = done.float()
                gstep += pc.num_envs
                if "final" in info:
                    fm = info["final_mask"].float()
                    ep_n += fm.sum()
                    for k2, v2 in info["final"].items():
                        ep_sum[k2] = ep_sum.get(k2, 0.0) + (v2 * fm).sum()

            # GAE. dones[s] = episode ended *after* step s (no bootstrap across it).
            prof.start("gae")
            with torch.no_grad(), amp():
                _, next_v = net(obs)
                next_v = next_v.float()
                adv = torch.zeros_like(rewards)
                last = 0
                for s in reversed(range(pc.num_steps)):
                    nv = next_v if s == pc.num_steps - 1 else values[s + 1]
                    nonterm = 1.0 - dones[s]
                    delta = rewards[s] + pc.gamma * nv * nonterm - values[s]
                    last = delta + pc.gamma * pc.gae_lambda * nonterm * last
                    adv[s] = last
                rets = adv + values
            prof.stop("gae")

            flat ={k: v.reshape((batch,) + v.shape[2:]) for k, v in buf.items()}
            b_a, b_lp = actions.reshape(batch, Z), logps.reshape(batch)
            b_adv, b_ret, b_v = adv.reshape(batch), rets.reshape(batch), values.reshape(batch)

            clipfracs = []
            prof.start("update")
            for _ in range(pc.update_epochs):
                perm = torch.randperm(batch, device=device)
                for st in range(0, batch, mb):
                    idx = perm[st : st + mb]
                    with amp():
                        _, nlp, ent, nv = net.act({k: v[idx] for k, v in flat.items()}, b_a[idx])
                    ratio = (nlp - b_lp[idx]).exp()
                    a_ = b_adv[idx]
                    a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - pc.clip_coef, 1 + pc.clip_coef)).mean()
                    v_clip = b_v[idx] + (nv - b_v[idx]).clamp(-pc.clip_coef, pc.clip_coef)
                    vl = 0.5 * torch.max((nv - b_ret[idx]) ** 2, (v_clip - b_ret[idx]) ** 2).mean()
                    loss = pg - pc.ent_coef * ent.mean() + pc.vf_coef * vl
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), pc.max_grad_norm)
                    opt.step()
                    clipfracs.append(((ratio - 1).abs() > pc.clip_coef).float().mean().item())
            prof.stop("update")
            update += 1

            sps = int(gstep / (time.time() - t_start))
            writer.add_scalar("train/pg_loss", pg.item(), gstep)
            writer.add_scalar("train/v_loss", vl.item(), gstep)
            writer.add_scalar("train/entropy", ent.mean().item(), gstep)
            writer.add_scalar("train/clipfrac", float(np.mean(clipfracs)), gstep)
            writer.add_scalar("train/lr", opt.param_groups[0]["lr"], gstep)
            writer.add_scalar("train/sps", sps, gstep)
            n_ep = float(ep_n)
            if n_ep > 0:
                em = {k2: float(v2) / n_ep for k2, v2 in ep_sum.items()}
                for k2, v2 in em.items():
                    writer.add_scalar(f"episode/{k2}", v2, gstep)
                if update % pc.log_every == 0:
                    print(f"[{stage.name}] step {gstep:>12,} | sps {sps:>7} | ret/ha {em['return_rs_ha']:>9.0f}"
                          f" | yield {em['rel_yield']:.3f} | water {em['water_m3_ha']:>5.0f} m3/ha"
                          f" | wp {em['wp_kg_m3']:.2f} | ent {ent.mean().item():.2f} | seasons {int(n_ep)}", flush=True)
                ep_sum, ep_n = {}, torch.zeros((), device=device)

            if update % pc.eval_every == 0 or gstep >= stage_end:
                prof.start("eval")
                m = evaluate_policy(net, val_cfg, bank, device, pc.eval_farm_seeds)
                prof.stop("eval")
                n_evals += 1
                if m["return_rs_ha"] > stage_best:
                    stage_best, stage_best_step, stall = m["return_rs_ha"], gstep, 0
                else:
                    stall += 1
                if pc.patience and stall >= pc.patience and gstep < stage_end:
                    print(f"   early stop: no validation gain in {stall} evals", flush=True)
                    stage_end, stopped_early = gstep, True
                for k2, v2 in m.items():
                    writer.add_scalar(f"val/{k2}", v2, gstep)
                print(f"   val: ret/ha {m['return_rs_ha']:.0f} | yield {m['rel_yield']:.3f} | "
                      f"water {m['water_m3_ha']:.0f} | wp {m['wp_kg_m3']:.2f}", flush=True)
                ckpt = {"net": net.state_dict(), "dims": (probe.f_zone, probe.f_farm, probe.k), "arch": arch,
                        "stage": stage.name, "step": gstep, "val": m}
                torch.save(ckpt, run_dir / "last.pt")
                prog = {"si": si, "stage": stage.name, "gstep": gstep, "update": update, "best": best,
                        "stage_log": stage_log, "stage_start": stage_start, "stage_end": stage_end,
                        "stage_best": stage_best, "stage_best_step": stage_best_step, "stall": stall}
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(),
                            "scaler": {"ret": scaler.ret, "mean": scaler.mean, "var": scaler.var,
                                         "count": scaler.count},
                            "rng": torch.get_rng_state(), "progress": prog}, rpath)
                if stage is stages[-1] and m["return_rs_ha"] > best:
                    best = m["return_rs_ha"]
                    torch.save(ckpt, run_dir / "best.pt")
                if gstep >= stage_end:
                    torch.save(ckpt, run_dir / f"stage_{stage.name}.pt")
        stage_log.append({"stage": stage.name, "budget_steps": stage.steps, "steps_run": gstep - stage_start,
                          "stopped_early": stopped_early, "best_val_return_rs_ha": None if stage_best == -np.inf
                          else float(stage_best), "best_val_step": int(stage_best_step)})
    wall = time.time() - t_start
    gpu_util = stop_gpu_sampler(sampler)
    writer.close()
    accel = device.type in ("cuda", "mps")
    gpu_hours = wall / 3600 if accel else 0.0
    cost = {
        "device": str(device),
        "profiled": pc.profile,
        "wall_clock_s": round(wall, 2),
        "gpu_hours": round(gpu_hours, 4),
        "rate_per_gpu_hour": pc.gpu_rate_per_hour,
        "est_cost": round(gpu_hours * pc.gpu_rate_per_hour, 4),
        "env_steps": gstep,
        "updates": update,
        "val_evals": n_evals,
        "stages": stage_log,
        "mpc_evals": 0,  # PPO runs no MPC; evaluate.py reports its own
        "gpu_util_mean_pct": None if gpu_util is None else round(gpu_util, 1),
        "phase_seconds": {k: round(v, 2) for k, v in prof.seconds.items()},
        "phase_calls": prof.calls,
        "git_commit": _git_commit(),
        "config_sha256": hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest()[:16],
    }
    (run_dir / "cost.json").write_text(json.dumps(cost, indent=2))
    print(f"cost: {wall/60:.1f} min on {device} | {gstep/1e6:.2f}M steps | "
          f"{gpu_hours:.3f} device-h | est ₹{cost['est_cost']:.0f}", flush=True)
    return net


def load_policy(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if "arch" in ck:  # dims = (f_zone, f_farm, k); arch = {"arch": name, "hidden": ..., ...}
        kw = dict(ck["arch"])
        net = build_net(kw.pop("arch"), *ck["dims"], **kw)
    else:  # v1 checkpoints: dims = (f_zone, f_farm, k, hidden), MLP net
        net = build_net("mlp", *ck["dims"])
    net = net.to(device)
    net.load_state_dict(ck["net"])
    return net, ck
