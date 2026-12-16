"""The batched torch MPC must cost plans the same way as the NumPy MPC (Phase 3 C7)."""

import numpy as np
import pytest
import torch

from terratwin.baselines.mpc import MPC
from terratwin.baselines.mpc_torch import TorchMPC
from terratwin.device import resolve_device
from terratwin.envs.irrigation import EnvConfig, IrrigationVecEnv
from terratwin.envs.irrigation_torch import TorchIrrigationVecEnv
from terratwin.twin.weather import WeatherBank

DEV = str(resolve_device("auto"))


@pytest.fixture(scope="module")
def bank():
    try:
        return WeatherBank.load()
    except FileNotFoundError:
        pytest.skip("weather not downloaded")


def _pair(bank, noise, n=12, steps=6, seed=7):
    """A NumPy env and a torch env in the same state, advanced by the same random actions."""
    cfg = EnvConfig(years=(2015, 2019), forecast_noise=noise, obs_noise=0.02 * noise)
    ref = IrrigationVecEnv(n, cfg, bank, seed=seed, autoreset=False)
    ref.reset()
    gpu = TorchIrrigationVecEnv(n, cfg, bank, device=DEV, pool_size=16, seed=seed)
    gpu.reset()
    gpu.load_state_from(ref)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        a = rng.integers(0, ref.k, (n, cfg.z_max))
        ref.step(a)
        gpu.step(torch.as_tensor(a, device=DEV))
    return ref, gpu


@pytest.mark.parametrize("noise", [0.0, 1.0])
@pytest.mark.parametrize("oracle", [False, True])
def test_horizon_inputs_match(bank, noise, oracle):
    ref, gpu = _pair(bank, noise)
    a = MPC(oracle=oracle)._horizon_inputs(ref)
    b = TorchMPC(oracle=oracle, device=DEV)._horizon_inputs(gpu)
    for k in ("et0", "rain", "kc", "zr", "ky", "stage", "power", "alive"):
        x = np.asarray(a[k], dtype=float)
        y = b[k].cpu().numpy().astype(float)
        np.testing.assert_allclose(y, x, rtol=1e-5, atol=1e-5, err_msg=k)
    np.testing.assert_array_equal(np.asarray(a["beyond"]), b["beyond"].cpu().numpy() > 0.5)


@pytest.mark.parametrize("noise", [0.0, 1.0])
def test_plan_cost_matches_numpy(bank, noise):
    ref, gpu = _pair(bank, noise)
    P, H, Z = 6, 7, ref.cfg.z_max
    rng = np.random.default_rng(1)
    # plans in [0, 8] h per zone, including zones that do not exist on some farms
    plans = rng.uniform(0.0, 8.0, size=(ref.n, P, H, Z))

    np_mpc, t_mpc = MPC(), TorchMPC(device=DEV)
    cost_np = np_mpc._cost(ref, plans, np_mpc._horizon_inputs(ref))
    cost_t = t_mpc._cost(gpu, torch.as_tensor(plans, dtype=torch.float32, device=DEV),
                         t_mpc._horizon_inputs(gpu)).cpu().numpy()
    scale = np.abs(cost_np).max()
    assert scale > 0
    err = np.abs(cost_t - cost_np).max() / scale
    assert err < 1e-3, f"max error {err:.2e} of the largest cost ({scale:.0f} ₹)"


def test_search_returns_valid_actions(bank):
    ref, gpu = _pair(bank, 1.0, n=8, steps=3)
    mpc = TorchMPC(device=DEV, seed=3)
    for _ in range(4):
        act = mpc(None, gpu)
        assert act.shape == (gpu.n, gpu.cfg.z_max) and act.dtype == torch.long
        mask = gpu.action_mask()
        chosen = mask.gather(2, act[..., None]).squeeze(-1)
        assert bool((chosen | ~gpu.valid).all()), "MPC chose a duration the power/pump limits forbid"
        obs, _, done, _ = gpu.step(act)
        assert torch.isfinite(obs["zones"]).all()
