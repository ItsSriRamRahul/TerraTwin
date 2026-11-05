"""Scheduler policy: a shared per-zone network with pooled farm context.

    farm scalars ─► MLP ─► f
    zone_z ⊕ f ─► MLP ─► e_z                       (same weights for every zone)
    ctx = [masked-mean(e), masked-max(e)]          (lets zones coordinate on shared limits)
    e_z ⊕ ctx ─► MLP ─► K logits (+ action mask)   (per-zone duration level)
    ctx ⊕ f ─► MLP ─► V(s)

Permutation-equivariant over zones and works for any zone count up to Z_max.
The attention + GRU version from ARCH §6.1 comes later (Phase 4b).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def _layer(i, o, std=np.sqrt(2)):
    layer = nn.Linear(i, o)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(i, h, o, out_std=np.sqrt(2), act=nn.Tanh):
    return nn.Sequential(_layer(i, h), act(), _layer(h, h), act(), _layer(h, o, out_std))


class SchedulerNet(nn.Module):
    def __init__(self, f_zone: int, f_farm: int, k: int, hidden: int = 128):
        super().__init__()
        self.farm_enc = nn.Sequential(_layer(f_farm, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh())
        self.zone_enc = nn.Sequential(_layer(f_zone + hidden, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh())
        self.pi = mlp(3 * hidden, hidden, k, out_std=0.01)
        self.v = mlp(3 * hidden, hidden, 1, out_std=1.0)

    def _encode(self, zones, farm, zmask):
        f = self.farm_enc(farm)  # (B, H)
        Z = zones.shape[1]
        e = self.zone_enc(torch.cat([zones, f[:, None].expand(-1, Z, -1)], -1))  # (B, Z, H)
        m = zmask[..., None]
        mean = (e * m).sum(1) / m.sum(1).clamp(min=1.0)
        mx = e.masked_fill(m == 0, -1e4).max(1).values
        ctx = torch.cat([mean, mx], -1)  # (B, 2H)
        return e, ctx, f

    def forward(self, obs):
        e, ctx, f = self._encode(obs["zones"], obs["farm"], obs["zone_mask"])
        Z = e.shape[1]
        logits = self.pi(torch.cat([e, ctx[:, None].expand(-1, Z, -1)], -1))
        logits = logits.masked_fill(~obs["action_mask"], -1e8)
        value = self.v(torch.cat([ctx, f], -1)).squeeze(-1)
        return logits, value

    def act(self, obs, action=None, deterministic=False):
        logits, value = self(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(-1) if deterministic else dist.sample()
        logp = dist.log_prob(action).sum(-1)
        ent = dist.entropy().sum(-1)
        return action, logp, ent, value


def to_torch(obs: dict, device) -> dict:
    out = {k: torch.as_tensor(v, device=device) for k, v in obs.items()}
    out["action_mask"] = out["action_mask"].bool()
    return out


class TorchPolicy:
    """Wrap a trained net as a baseline-style callable for evaluation."""

    def __init__(self, net: SchedulerNet, device="cpu", deterministic=True, name="ppo"):
        self.net, self.device, self.det, self.name = net.eval(), device, deterministic, name

    @torch.no_grad()
    def __call__(self, obs, env):
        a, *_ = self.net.act(to_torch(obs, self.device), deterministic=self.det)
        return a.cpu().numpy()
