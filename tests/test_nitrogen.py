"""v2 nitrogen fertigation: mass balance, action semantics and the N-stress yield effect."""

import numpy as np
import pytest

from terratwin.envs.irrigation import EnvConfig, IrrigationVecEnv
from terratwin.twin.nitrogen import UREA_N_FRACTION, NParams
from terratwin.twin.weather import WeatherBank


@pytest.fixture(scope="module")
def bank():
    try:
        return WeatherBank.load()
    except FileNotFoundError:
        pytest.skip("weather not downloaded")


def _cfg(**kw):
    return EnvConfig(years=(2015, 2019), nitrogen=NParams(), **kw)


def test_action_space_is_joint(bank):
    cfg = _cfg()
    env = IrrigationVecEnv(2, cfg, bank, seed=1)
    assert env.kn == len(NParams().levels) and env.k == env.kh * env.kn
    m = env.reset()["action_mask"]
    # hours 0 with dose 0 is always valid; hours 0 with any dose is not
    assert m[..., 0].all()
    assert not m[..., 1 : env.kn].any()


def test_mass_balance(bank):
    """Every day: the zone pool moves by mineralisation + applied − uptake − leached, and stays ≥ 0."""
    cfg = _cfg()
    p = cfg.nitrogen
    env = IrrigationVecEnv(32, cfg, bank, seed=3, autoreset=False)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(120):
        before = env.n_soil.copy()
        applied_before, up_before = env.n_applied.copy(), env.n_up_cum.copy()
        act = (rng.random((env.n, cfg.z_max, env.k)) * env.action_mask()).argmax(-1)
        _, _, done, _ = env.step(act)
        applied = env.n_applied - applied_before
        up = env.n_up_cum - up_before
        # leaching is not returned by step, so solve for it and check it is non-negative
        leach = before + p.mineral * env.valid + applied - up - env.n_soil
        v = env.valid
        assert (leach[v] >= -1e-9).all(), "negative leaching"
        assert (env.n_soil[v] >= -1e-9).all(), "negative soil N"
        assert (up[v] <= p.u_total + 1e-9).all()
        if done.any():  # autoreset rewrites finished farms; stop the check there
            break


def test_dose_only_with_pump_run(bank):
    cfg = _cfg()
    env = IrrigationVecEnv(8, cfg, bank, seed=4, autoreset=False)
    env.reset()
    # hours index 0 (no pumping) with the largest dose requested in every zone
    act = np.full((8, cfg.z_max), len(NParams().levels) - 1)
    env.step(act)
    assert (env.n_applied == 0).all(), "N applied on a day with no pumping"


def test_n_stress_reduces_yield(bank):
    """Same irrigation; the unfertilised farm must lose yield to N, and pays no N cost."""
    cfg = _cfg()
    n = 16
    top = len(cfg.nitrogen.levels) - 1

    def run(dose_idx):
        env = IrrigationVecEnv(n, cfg, bank, seed=7, autoreset=False)
        env.reset(options={"seeds": list(range(n))})
        for _ in range(200):
            m = env.action_mask()
            # largest feasible hours on every zone; dose only on those irrigation days
            hmax = np.where(m[..., ::env.kn], np.arange(env.kh), 0).max(-1)
            act = hmax * env.kn + np.where(hmax > 0, dose_idx, 0)
            _, _, done, info = env.step(act)
            if done.any():
                return info["final"]
        raise AssertionError("no harvest")

    none = run(0)
    fert = run(top)
    assert (none["n_kg_ha"] == 0).all()
    assert fert["n_kg_ha"].mean() > 0
    assert fert["rel_yield"].mean() > none["rel_yield"].mean()
    expected = fert["n_kg_ha"] / UREA_N_FRACTION * cfg.prices.urea_rs_per_kg
    np.testing.assert_allclose(fert["n_cost_rs_ha"], expected, rtol=1e-6)
