"""Scheduler policy: a shared per-zone network with pooled farm context.

    farm scalars ─► MLP ─► f
    zone_z ⊕ f ─► MLP ─► e_z                       (same weights for every zone)
    ctx = [masked-mean(e), masked-max(e)]          (lets zones coordinate on shared limits)
    e_z ⊕ ctx ─► MLP ─► K logits (+ action mask)   (per-zone duration level)
    ctx ⊕ f ─► MLP ─► V(s)

Permutation-equivariant over zones and works for any zone count up to Z_max.
``AttnSchedulerNet`` (below) replaces the pooled context with self-attention across zones;
the GRU memory from ARCH §6.1 comes later.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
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
        # fp32 outputs even under bf16 autocast: log-probs and values must not lose precision
        logits, value = logits.float(), value.float()
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(-1) if deterministic else dist.sample()
        logp = dist.log_prob(action).sum(-1)
        ent = dist.entropy().sum(-1)
        return action, logp, ent, value


class GroupedQueryAttention(nn.Module):
    """Self-attention with ``n_kv_heads`` key/value heads shared by ``n_heads`` query heads.

    ``n_kv_heads == n_heads`` is standard multi-head attention (MHA); ``n_kv_heads < n_heads``
    is grouped-query attention (GQA); ``n_kv_heads == 1`` is multi-query attention (MQA).
    """

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int | None = None, dropout: float = 0.0):
        super().__init__()
        n_kv_heads = n_kv_heads or n_heads
        if dim % n_heads or n_heads % n_kv_heads:
            raise ValueError(f"need dim % n_heads == 0 and n_heads % n_kv_heads == 0 "
                             f"(dim={dim}, n_heads={n_heads}, n_kv_heads={n_kv_heads})")
        self.h, self.kv, self.d = n_heads, n_kv_heads, dim // n_heads
        self.q = nn.Linear(dim, n_heads * self.d)
        self.k = nn.Linear(dim, n_kv_heads * self.d)
        self.v = nn.Linear(dim, n_kv_heads * self.d)
        self.o = nn.Linear(n_heads * self.d, dim)
        self.dropout = dropout

    def forward(self, x, key_mask):
        """``x``: (B, S, D); ``key_mask``: (B, S) bool, True = token can be attended to."""
        B, S, _ = x.shape
        q = self.q(x).view(B, S, self.h, self.d).transpose(1, 2)  # (B, h, S, d)
        k = self.k(x).view(B, S, self.kv, self.d).transpose(1, 2)  # (B, kv, S, d)
        v = self.v(x).view(B, S, self.kv, self.d).transpose(1, 2)
        if self.kv != self.h:
            k = k.repeat_interleave(self.h // self.kv, dim=1)
            v = v.repeat_interleave(self.h // self.kv, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :],
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(B, S, self.h * self.d))


class AttnBlock(nn.Module):
    """Pre-LayerNorm transformer block (no positional encoding: zones are an unordered set)."""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int | None, ff_mult: int = 2):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = GroupedQueryAttention(dim, n_heads, n_kv_heads)
        self.ff = nn.Sequential(nn.Linear(dim, ff_mult * dim), nn.GELU(), nn.Linear(ff_mult * dim, dim))

    def forward(self, x, key_mask):
        x = x + self.attn(self.ln1(x), key_mask)
        return x + self.ff(self.ln2(x))


class AttnSchedulerNet(nn.Module):
    """Scheduler policy with self-attention across zones (ARCH §6.1, without the GRU).

        farm scalars ─► MLP ─► f ─► farm token t_0
        zone_z ⊕ f ─► MLP ─► zone token t_z
        [t_0, t_1..t_Z] ─► n_layers × (MHA/GQA + FFN), padded zones masked out as keys
        t_z ⊕ t_0 ─► MLP ─► K logits (+ action mask)
        t_0 ⊕ masked-mean(t_z) ─► MLP ─► V(s)

    Zones see each other's state directly, so they can trade off shared pump/power hours
    (e.g. a zone waits because another is drier and at a more sensitive stage).
    Still permutation-equivariant over zones and works for any zone count up to Z_max.
    """

    def __init__(self, f_zone: int, f_farm: int, k: int, hidden: int = 128,
                 n_layers: int = 2, n_heads: int = 4, n_kv_heads: int | None = None):
        super().__init__()
        self.farm_enc = nn.Sequential(_layer(f_farm, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh())
        self.zone_enc = nn.Sequential(_layer(f_zone + hidden, hidden), nn.Tanh(), _layer(hidden, hidden))
        self.farm_tok = _layer(hidden, hidden, std=1.0)
        self.blocks = nn.ModuleList(AttnBlock(hidden, n_heads, n_kv_heads) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(hidden)
        self.pi = mlp(2 * hidden, hidden, k, out_std=0.01)
        self.v = mlp(2 * hidden, hidden, 1, out_std=1.0)

    def forward(self, obs):
        zones, zmask = obs["zones"], obs["zone_mask"]
        B, Z, _ = zones.shape
        f = self.farm_enc(obs["farm"])  # (B, H)
        tz = self.zone_enc(torch.cat([zones, f[:, None].expand(-1, Z, -1)], -1))  # (B, Z, H)
        x = torch.cat([self.farm_tok(f)[:, None], tz], 1)  # (B, 1+Z, H)
        # The farm token is always valid, so no query ever has an empty key set.
        key_mask = torch.cat([torch.ones_like(zmask[:, :1]), zmask], 1) > 0
        for blk in self.blocks:
            x = blk(x, key_mask)
        x = self.ln_f(x)
        t0, tz = x[:, 0], x[:, 1:]
        logits = self.pi(torch.cat([tz, t0[:, None].expand(-1, Z, -1)], -1))
        logits = logits.masked_fill(~obs["action_mask"], -1e8)
        m = zmask[..., None]
        pooled = (tz * m).sum(1) / m.sum(1).clamp(min=1.0)
        value = self.v(torch.cat([t0, pooled], -1)).squeeze(-1)
        return logits, value

    act = SchedulerNet.act


def build_net(arch: str, f_zone: int, f_farm: int, k: int, hidden: int = 128, **attn_kw) -> nn.Module:
    """``arch``: ``"mlp"`` (pooled-context SchedulerNet) or ``"attn"`` (AttnSchedulerNet)."""
    if arch == "mlp":
        return SchedulerNet(f_zone, f_farm, k, hidden)
    if arch == "attn":
        return AttnSchedulerNet(f_zone, f_farm, k, hidden, **attn_kw)
    raise ValueError(f"unknown arch {arch!r}; expected 'mlp' or 'attn'")


def to_torch(obs: dict, device) -> dict:
    out = {k: torch.as_tensor(v, device=device) for k, v in obs.items()}
    out["action_mask"] = out["action_mask"].bool()
    return out


class TorchPolicy:
    """Wrap a trained net as a baseline-style callable for evaluation."""

    def __init__(self, net: nn.Module, device="cpu", deterministic=True, name="ppo"):
        self.net, self.device, self.det, self.name = net.eval(), device, deterministic, name

    @torch.no_grad()
    def __call__(self, obs, env):
        a, *_ = self.net.act(to_torch(obs, self.device), deterministic=self.det)
        return a.cpu().numpy()
