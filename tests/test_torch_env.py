"""The GPU env must reproduce the NumPy reference env step for step."""

import numpy as np
import pytest
import torch

from terratwin.device import resolve_device
from terratwin.envs.irrigation import EnvConfig, IrrigationVecEnv
from terratwin.envs.irrigation_torch import TorchIrrigationVecEnv
from terratwin.twin.weather import WeatherBank

DEV = str(resolve_device("auto"))  # cuda, else mps, else cpu


@pytest.fixture(scope="module")
def bank():
    try:
        return WeatherBank.load()
    except FileNotFoundError:
        pytest.skip("weather not downloaded")


@pytest.mark.parametrize("noise,policy", [(0.0, "random"), (1.0, "random"), (0.0, "max"), (1.0, "max")])
def test_matches_numpy_reference(bank, noise, policy):
    cfg = EnvConfig(years=(2015, 2019), forecast_noise=noise, obs_noise=0.02 * noise)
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
        else:  # full irrigation: no failures, so the comparison runs to harvest
            act = o_ref["action_mask"].sum(-1) - 1
        o_ref, r_ref, d_ref, i_ref = ref.step(act)
        o_gpu, r_gpu, d_gpu, i_gpu = gpu.step(torch.as_tensor(act, device=DEV))
        np.testing.assert_allclose(i_gpu["hours"].cpu().numpy(), i_ref["hours"], atol=1e-5)
        np.testing.assert_allclose(r_gpu.cpu().numpy(), r_ref, rtol=2e-3, atol=2e-3, err_msg=f"reward day {day}")
        np.testing.assert_array_equal(d_gpu.cpu().numpy(), d_ref)
        if d_ref.any():
            # Episode metrics for the farms that finished
            idx = i_ref["final_idx"]
            for key in ("rel_yield", "water_m3_ha", "return_rs_ha", "dp_mm"):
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
