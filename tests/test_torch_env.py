"""The GPU env must reproduce the NumPy reference env step for step."""

import numpy as np
import pytest
import torch

from terratwin.device import resolve_device
from terratwin.envs.irrigation import EnvConfig, IrrigationVecEnv
from terratwin.envs.irrigation_torch import TorchIrrigationVecEnv
from terratwin.twin.nitrogen import NParams
from terratwin.twin.weather import WeatherBank

DEV = str(resolve_device("auto"))  # cuda, else mps, else cpu


@pytest.fixture(scope="module")
def bank():
    try:
        return WeatherBank.load()
    except FileNotFoundError:
        pytest.skip("weather not downloaded")


def last_valid(mask):
    """Index of the last allowed joint action per zone (works for non-contiguous masks)."""
    return np.where(mask, np.arange(mask.shape[-1]), 0).max(-1)


@pytest.mark.parametrize("nitrogen", [False, True])
@pytest.mark.parametrize("noise,policy", [(0.0, "random"), (1.0, "random"), (0.0, "max"), (1.0, "max")])
def test_matches_numpy_reference(bank, noise, policy, nitrogen):
    cfg = EnvConfig(years=(2015, 2019), forecast_noise=noise, obs_noise=0.02 * noise,
                    nitrogen=NParams() if nitrogen else None)
    n = 64
    ref = IrrigationVecEnv(n, cfg, bank, seed=5, autoreset=False)
    ref.reset()
    gpu = TorchIrrigationVecEnv(n, cfg, bank, device=DEV, pool_size=16)
    gpu.reset()
    gpu.load_state_from(ref)

    rng = np.random.default_rng(0)
    o_ref = ref._obs()
    o_gpu = gpu._obs()
    for day in range(140):
        for k in o_ref:
            np.testing.assert_allclose(o_gpu[k].cpu().numpy().astype(float), o_ref[k].astype(float),
                                       rtol=2e-3, atol=2e-3, err_msg=f"obs {k} day {day}")
        if policy == "random":
            act = (rng.random((n, cfg.z_max, ref.k)) * o_ref["action_mask"]).argmax(-1)
        else:  # full irrigation (and the largest N dose): no failures, so the run reaches harvest
            act = last_valid(o_ref["action_mask"])
        o_ref, r_ref, d_ref, i_ref = ref.step(act)
        o_gpu, r_gpu, d_gpu, i_gpu = gpu.step(torch.as_tensor(act, device=DEV))
        np.testing.assert_allclose(i_gpu["hours"].cpu().numpy(), i_ref["hours"], atol=1e-5)
        np.testing.assert_allclose(r_gpu.cpu().numpy(), r_ref, rtol=2e-3, atol=2e-3, err_msg=f"reward day {day}")
        np.testing.assert_array_equal(d_gpu.cpu().numpy(), d_ref)
        if nitrogen:  # farms that just finished were reset on the GPU side; compare the running ones
            running = ~d_ref
            np.testing.assert_allclose(gpu.n_soil.cpu().numpy()[running], ref.n_soil[running],
                                       rtol=2e-3, atol=2e-2, err_msg=f"n_soil day {day}")
        if d_ref.any():
            # Episode metrics for the farms that finished
            idx = i_ref["final_idx"]
            keys = ("rel_yield", "water_m3_ha", "return_rs_ha", "dp_mm")
            if nitrogen:
                keys += ("n_kg_ha", "n_up_kg_ha", "n_cost_rs_ha")
            for key in keys:
                np.testing.assert_allclose(i_gpu["final"][key].cpu().numpy()[idx], i_ref["final"][key],
                                           rtol=2e-3, atol=1e-2, err_msg=key)
            if policy == "max":
                assert day >= 110  # reached harvest, not an early failure
            break  # GPU env auto-resets; the reference does not


def test_autoreset_and_throughput(bank):
    env = TorchIrrigationVecEnv(256, EnvConfig(), bank, device=DEV, pool_size=64)
    obs = env.reset()
    finished = 0
    for _ in range(300):
        m = obs["action_mask"]
        act = (torch.rand(m.shape, device=DEV) * m).argmax(-1)
        obs, r, d, info = env.step(act)
        assert torch.isfinite(r).all()
        finished += int(d.sum())
    assert finished >= 256  # every farm finished at least one season
    assert (env.t < env.season_len).all()
