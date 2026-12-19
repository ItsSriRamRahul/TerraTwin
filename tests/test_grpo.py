"""GRPO building blocks (Phase 3 §1.4): shared season draws, group advantages, KL estimator."""

import pytest
import torch

from terratwin.agents.grpo import group_advantages, k3_kl, share_group_draws, _rollout
from terratwin.agents.scheduler_net import build_net
from terratwin.device import resolve_device
from terratwin.envs.irrigation import EnvConfig
from terratwin.envs.irrigation_torch import TorchIrrigationVecEnv
from terratwin.twin.weather import WeatherBank

DEV = str(resolve_device("auto"))


@pytest.fixture(scope="module")
def bank():
    try:
        return WeatherBank.load()
    except FileNotFoundError:
        pytest.skip("weather not downloaded")


def test_group_advantages_zero_sum_and_zero_variance():
    R = torch.tensor([1.0, 3.0, 2.0, 6.0,  5.0, 5.0, 5.0, 5.0])  # second group has no spread
    A, zero = group_advantages(R, G=4)
    assert torch.allclose(A.view(2, 4).sum(1), torch.zeros(2), atol=1e-5)
    assert zero.tolist() == [False, True]
    assert torch.all(A[4:] == 0)
    # the best replica in a group gets the largest advantage
    assert A[3] > A[1] > A[2] > A[0]


def test_kl_estimator_nonnegative_and_zero_at_equality():
    lp = torch.randn(1000) * 2
    ref = lp + torch.randn(1000) * 0.5
    assert bool((k3_kl(lp, ref) >= -1e-6).all())
    assert torch.allclose(k3_kl(lp, lp), torch.zeros_like(lp), atol=1e-6)


def test_replicas_share_draws_then_diverge(bank):
    G, n_groups = 4, 3
    cfg = EnvConfig(years=(2015, 2019), forecast_noise=1.0, obs_noise=0.02)
    env = TorchIrrigationVecEnv(G * n_groups, cfg, bank, device=DEV, seed=11, pool_size=64, autoreset=False)
    env.reset()
    share_group_draws(env, G)
    for name in ("power", "et0", "rain", "season_len", "fc_rain_false", "obs_eps", "taw_per_m", "area"):
        x = getattr(env, name).view(n_groups, G, -1) if getattr(env, name).dim() > 1 else getattr(env, name).view(n_groups, G)
        assert bool((x == x[:, :1]).all()), name
    # different actions: the replicas must separate
    gen = torch.Generator(device="cpu").manual_seed(0)
    dr_before = env.dr.clone()
    for step in range(5):
        a = torch.randint(0, env.k, (env.n, cfg.z_max), generator=gen).to(DEV)
        env.step(a)
    dr = env.dr.view(n_groups, G, -1)
    assert not bool((dr == dr[:, :1]).all()), "replicas should diverge under different actions"
    assert not torch.equal(dr_before, env.dr)


def test_rollout_gives_one_return_per_replica_and_stops(bank):
    G, n_groups = 4, 4
    cfg = EnvConfig(years=(2015, 2019), forecast_noise=1.0)
    env = TorchIrrigationVecEnv(G * n_groups, cfg, bank, device=DEV, seed=5, pool_size=64, autoreset=False)
    net = build_net("mlp", f_zone=env.f_zone, f_farm=env.f_farm, k=env.k, hidden=32).to(DEV)
    obs, acts, lp, alive, R = _rollout(env, net, G)
    assert R.shape == (G * n_groups,)
    assert bool((R != 0).all())
    # replicas of one farm-season share their season length; a replica can stop earlier if its
    # crop fails under its own actions, so the days alive are bounded by the shared length
    sl = env.season_len.view(n_groups, G)
    assert bool((sl == sl[:, :1]).all())
    days = alive.sum(0).view(n_groups, G)
    assert bool((days <= sl).all())
    assert alive.shape[1] == G * n_groups
