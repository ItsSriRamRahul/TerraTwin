"""CleanRL-style PPO for the vectorised irrigation env (masked MultiDiscrete actions).

One training "stage" = one env config + a step budget. ``train`` runs a list of stages
(the curriculum) with the same network, optimiser and reward normaliser.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..envs.irrigation import EnvConfig, IrrigationVecEnv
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
    device: str = "cuda"
    engine: str = "torch"  # "torch" = GPU twin, "numpy" = CPU reference twin
    pool_size: int = 20000  # pre-sampled farm structures for the GPU twin
    eval_every: int = 20  # updates
    log_every: int = 1  # updates
    eval_farm_seeds: int = 2


@dataclass
class Stage:
    name: str
    steps: int
    env: dict = field(default_factory=dict)


class RewardScaler:
    """Scale rewards by the running std of the discounted return (as in CleanRL/SB3).
    Works on torch tensors and keeps its statistics on the same device."""

    def __init__(self, n, gamma, device):
        self.ret = torch.zeros(n, dtype=torch.float64, device=device)
        self.mean = torch.zeros((), dtype=torch.float64, device=device)
        self.var = torch.ones((), dtype=torch.float64, device=device)
        self.count = 1e-4
        self.gamma = gamma

    def __call__(self, r, done):
        self.ret = self.ret * self.gamma + r.double()
        bm, bv, bc = self.ret.mean(), self.ret.var(unbiased=False), self.ret.numel()
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d**2 * self.count * bc / tot) / tot
        self.count = tot
        self.ret = torch.where(done, 0.0, self.ret)
        return (r.double() / torch.sqrt(self.var + 1e-8)).float()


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
        setattr(cfg, k, tuple(v) if isinstance(v, list) and k == "years" else v)
    return cfg


def evaluate_policy(net, env_cfg: EnvConfig, bank, device, farm_seeds=2):
    env, opt = eval_env(env_cfg, bank, farm_seeds)
    return summarise(run_season(TorchPolicy(net, device), env, opt))


def train(stages: list[Stage], pc: PPOConfig, run_dir: Path, base_env: dict | None = None,
          val_years=(2015, 2019)):
    from torch.utils.tensorboard import SummaryWriter

    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(pc.device if torch.cuda.is_available() or pc.device == "cpu" else "cpu")
    torch.manual_seed(pc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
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

    gstep, update = 0, 0
    best = -np.inf
    t_start = time.time()
    for stage in stages:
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
        stage_end = gstep + stage.steps

        while gstep < stage_end:
            frac = gstep / total_steps
            for g in opt.param_groups:
                g["lr"] = pc.lr * (1 - frac * (1 - pc.lr_final_frac))

            for s in range(pc.num_steps):
                for k in buf:
                    buf[k][s] = obs[k]
                with torch.no_grad():
                    a, lp, _, v = net.act(obs)
                actions[s], logps[s], values[s] = a, lp, v
                obs, r, done, info = env.step(a)
                rewards[s] = scaler(r, done)
                dones[s] = done.float()
                gstep += pc.num_envs
                if "final" in info:
                    fm = info["final_mask"].float()
                    ep_n += fm.sum()
                    for k2, v2 in info["final"].items():
                        ep_sum[k2] = ep_sum.get(k2, 0.0) + (v2 * fm).sum()

            # GAE. dones[s] = episode ended *after* step s (no bootstrap across it).
            with torch.no_grad():
                _, next_v = net(obs)
                adv = torch.zeros_like(rewards)
                last = 0
                for s in reversed(range(pc.num_steps)):
                    nv = next_v if s == pc.num_steps - 1 else values[s + 1]
                    nonterm = 1.0 - dones[s]
                    delta = rewards[s] + pc.gamma * nv * nonterm - values[s]
                    last = delta + pc.gamma * pc.gae_lambda * nonterm * last
                    adv[s] = last
                rets = adv + values

            flat = {k: v.reshape((batch,) + v.shape[2:]) for k, v in buf.items()}
            b_a, b_lp = actions.reshape(batch, Z), logps.reshape(batch)
            b_adv, b_ret, b_v = adv.reshape(batch), rets.reshape(batch), values.reshape(batch)

            clipfracs = []
            for _ in range(pc.update_epochs):
                perm = torch.randperm(batch, device=device)
                for st in range(0, batch, mb):
                    idx = perm[st : st + mb]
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
                m = evaluate_policy(net, val_cfg, bank, device, pc.eval_farm_seeds)
                for k2, v2 in m.items():
                    writer.add_scalar(f"val/{k2}", v2, gstep)
                print(f"   val: ret/ha {m['return_rs_ha']:.0f} | yield {m['rel_yield']:.3f} | "
                      f"water {m['water_m3_ha']:.0f} | wp {m['wp_kg_m3']:.2f}", flush=True)
                ckpt = {"net": net.state_dict(), "dims": (probe.f_zone, probe.f_farm, probe.k), "arch": arch,
                        "stage": stage.name, "step": gstep, "val": m}
                torch.save(ckpt, run_dir / "last.pt")
                if stage is stages[-1] and m["return_rs_ha"] > best:
                    best = m["return_rs_ha"]
                    torch.save(ckpt, run_dir / "best.pt")
                if gstep >= stage_end:
                    torch.save(ckpt, run_dir / f"stage_{stage.name}.pt")
    writer.close()
    return net


def load_policy(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if "arch" in ck:
        net = build_net(*ck["dims"], **ck["arch"])
    else:  # v1 checkpoints: dims = (f_zone, f_farm, k, hidden), MLP net
        net = build_net("mlp", *ck["dims"])
    net = net.to(device)
    net.load_state_dict(ck["net"])
    return net, ck
