import numpy as np
import pytest

torch = pytest.importorskip("torch")

from terratwin.agents.scheduler_net import (  # noqa: E402
    AttnSchedulerNet, GroupedQueryAttention, SchedulerNet, build_net,
)

F_ZONE, F_FARM, K, Z = 15, 25, 7, 8


def _obs(B=4, n_valid=(3, 8, 1, 5), seed=0):
    g = torch.Generator().manual_seed(seed)
    zmask = torch.zeros(B, Z)
    for b, n in enumerate(n_valid):
        zmask[b, :n] = 1
    amask = torch.ones(B, Z, K, dtype=torch.bool)
    # padded zones may only pick "0 h" (explicit mask: boolean-index + slice assignment differs across torch versions)
    amask[..., 1:] &= (zmask[..., None] > 0)
    return {
        "zones": torch.randn(B, Z, F_ZONE, generator=g) * zmask[..., None],
        "farm": torch.randn(B, F_FARM, generator=g),
        "zone_mask": zmask,
        "action_mask": amask,
    }


@pytest.mark.parametrize("n_heads,n_kv", [(4, 4), (4, 2), (4, 1)])  # MHA, GQA, MQA
def test_gqa_matches_reference(n_heads, n_kv):
    torch.manual_seed(0)
    attn = GroupedQueryAttention(32, n_heads, n_kv).eval()
    x = torch.randn(2, 5, 32)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    out = attn(x, mask)
    # reference: explicit softmax attention with shared K/V per group
    d = 32 // n_heads
    q = attn.q(x).view(2, 5, n_heads, d)
    k = attn.k(x).view(2, 5, n_kv, d).repeat_interleave(n_heads // n_kv, 2)
    v = attn.v(x).view(2, 5, n_kv, d).repeat_interleave(n_heads // n_kv, 2)
    s = torch.einsum("bqhd,bkhd->bhqk", q, k) / d**0.5
    s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
    ref = attn.o(torch.einsum("bhqk,bkhd->bqhd", s.softmax(-1), v).reshape(2, 5, 32))
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_gqa_rejects_bad_heads():
    with pytest.raises(ValueError):
        GroupedQueryAttention(32, 4, 3)


@pytest.mark.parametrize("arch", ["mlp", "attn"])
def test_shapes_and_masking(arch):
    net = build_net(arch, F_ZONE, F_FARM, K, hidden=32)
    obs = _obs()
    logits, value = net(obs)
    assert logits.shape == (4, Z, K) and value.shape == (4,)
    assert torch.isfinite(value).all()
    a, logp, ent, v = net.act(obs)
    assert a.shape == (4, Z) and logp.shape == (4,)
    assert (a[obs["zone_mask"] == 0] == 0).all()  # padded zones forced to 0 h


def test_attn_permutation_equivariant():
    torch.manual_seed(0)
    net = AttnSchedulerNet(F_ZONE, F_FARM, K, hidden=32, n_heads=4, n_kv_heads=2).eval()
    obs = _obs(B=1, n_valid=(5,))
    perm = torch.tensor([3, 0, 4, 1, 2, 5, 6, 7])
    pobs = {k: (v[:, perm] if k != "farm" else v) for k, v in obs.items()}
    l1, v1 = net(obs)
    l2, v2 = net(pobs)
    torch.testing.assert_close(l1[:, perm], l2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v1, v2, atol=1e-5, rtol=1e-5)


def test_attn_ignores_padded_zones():
    torch.manual_seed(0)
    net = AttnSchedulerNet(F_ZONE, F_FARM, K, hidden=32).eval()
    obs = _obs(B=1, n_valid=(3,))
    junk = dict(obs, zones=obs["zones"].clone())
    junk["zones"][:, 3:] = 100.0  # garbage in padded slots must not change valid outputs
    l1, v1 = net(obs)
    l2, v2 = net(junk)
    torch.testing.assert_close(l1[:, :3], l2[:, :3])
    torch.testing.assert_close(v1, v2)


def test_attn_zones_interact():
    """Unlike a per-zone MLP, a zone's logits must depend on the other zones' state."""
    torch.manual_seed(0)
    net = AttnSchedulerNet(F_ZONE, F_FARM, K, hidden=32).eval()
    obs = _obs(B=1, n_valid=(3,))
    other = dict(obs, zones=obs["zones"].clone())
    other["zones"][:, 2] += 1.0
    assert not torch.allclose(net(obs)[0][:, 0], net(other)[0][:, 0])


def test_attn_backward():
    net = AttnSchedulerNet(F_ZONE, F_FARM, K, hidden=32, n_heads=4, n_kv_heads=1)
    obs = _obs()
    _, logp, ent, v = net.act(obs, action=torch.zeros(4, Z, dtype=torch.long))
    (logp.mean() + ent.mean() + v.pow(2).mean()).backward()
    grads = [p.grad for p in net.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_mlp_is_default_and_unchanged():
    assert isinstance(build_net("mlp", F_ZONE, F_FARM, K, 32), SchedulerNet)
    with pytest.raises(ValueError):
        build_net("lstm", F_ZONE, F_FARM, K, 32)
