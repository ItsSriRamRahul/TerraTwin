"""Training-efficiency options (Phase 3 C1, C4): bf16 autocast keeps the policy's outputs in fp32."""

import pytest
import torch

from terratwin.agents.ppo import _amp_ctx
from terratwin.agents.scheduler_net import build_net
from terratwin.envs.irrigation import EnvConfig, IrrigationVecEnv
from terratwin.twin.weather import WeatherBank


def test_unknown_amp_mode_rejected():
    with pytest.raises(ValueError):
        _amp_ctx("fp8", torch.device("cpu"))


def test_bf16_autocast_keeps_fp32_outputs():
    try:
        bank = WeatherBank.load()
    except FileNotFoundError:
        pytest.skip("weather not downloaded")
    env = IrrigationVecEnv(32, EnvConfig(), bank, seed=0)
    obs = env.reset()
    obs = {k: torch.as_tensor(v) for k, v in obs.items()}
    net = build_net("mlp", f_zone=env.f_zone, f_farm=env.f_farm, k=env.k, hidden=32)
    amp = _amp_ctx("bf16", torch.device("cpu"))
    with torch.no_grad(), amp():
        a, lp, ent, v = net.act(obs)
    assert lp.dtype == torch.float32 and ent.dtype == torch.float32 and v.dtype == torch.float32
    with torch.no_grad():
        _, lp32, _, _ = net.act(obs, a)
    # bf16 rounding in the hidden layers; log-probs should still agree closely
    assert torch.allclose(lp, lp32, atol=0.2)
