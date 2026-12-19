import numpy as np
import pytest

from terratwin.baselines.rules import FAO56Checkbook, NoIrrigation, RandomPolicy
from terratwin.envs.irrigation import EnvConfig, IrrigationScheduleEnv, IrrigationVecEnv
from terratwin.eval.rollout import eval_env, run_season
from terratwin.twin.crop import FLOWERING, KY_STAGE_NAMES, MAIZE_RABI, CropParams, crop_curves
from terratwin.twin.water_balance import stress_coefficient, water_balance_step
from terratwin.twin.weather import WeatherBank
from terratwin.twin.yield_response import relative_yield


@pytest.fixture(scope="module")
def bank():
    try:
        return WeatherBank.load()
    except FileNotFoundError:
        pytest.skip("weather not downloaded (run scripts/fetch_weather.py)")


# ---------------------------------------------------------------- twin
def test_ks_shape():
    taw, p = 100.0, 0.5
    assert stress_coefficient(0.0, taw, p) == 1.0
    assert stress_coefficient(50.0, taw, p) == 1.0
    assert stress_coefficient(75.0, taw, p) == pytest.approx(0.5)
    assert stress_coefficient(100.0, taw, p) == 0.0


def test_water_balance_mass_conservation():
    rng = np.random.default_rng(0)
    dr = rng.uniform(0, 80, 1000)
    taw = np.full(1000, 100.0)
    rain = rng.exponential(5, 1000)
    irr = rng.uniform(0, 30, 1000)
    etc = rng.uniform(2, 8, 1000)
    ws = water_balance_step(dr, taw, 0.5, etc, rain, irr)
    # Δstorage = inputs - ETa - DP   (storage = TAW - Dr); no clipping at TAW here
    lhs = (taw - ws.dr) - (taw - dr)
    rhs = rain + irr - ws.eta - ws.dp
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)
    assert np.all(ws.dp >= 0) and np.all(ws.dr >= 0)


def test_crop_curves():
    cc = crop_curves(MAIZE_RABI, np.array([1.0]), np.array([1.2]), 150)
    assert cc.season_len[0] == 125
    assert cc.kc[0, 0] == pytest.approx(0.30)
    assert cc.kc[0, 60] == pytest.approx(1.2)
    assert cc.zr[0, 0] == pytest.approx(0.2) and cc.zr[0, 80] == pytest.approx(0.9)
    assert cc.ky[0, 70] == pytest.approx(1.5)  # flowering
    assert cc.kc[0, 130] == 0 and cc.ky_stage_id[0, 130] == -1


def test_no_stage_penalises_deficit_more_than_flowering():
    """Per-mm yield penalty Ky_s / ΣETc_s must peak at flowering.

    A separate establishment stage (Ky 0.4 over ~22 mm ETc) made a 1 mm seedling deficit cost
    more than at flowering, and PPO learned to over-irrigate early in the season.
    """
    cc = crop_curves(MAIZE_RABI, np.array([0.85, 1.0, 1.15]), np.array([1.15, 1.2, 1.25]), 150)
    for i in range(3):
        T = cc.season_len[i]
        et0 = np.linspace(3.5, 6.0, T)  # rabi ET0 ramp, Nov -> Mar
        etc = cc.kc[i, :T] * et0
        sid = cc.ky_stage_id[i, :T]
        per_mm = np.array([MAIZE_RABI.ky_stage[s] / etc[sid == s].sum() for s in range(len(KY_STAGE_NAMES))])
        assert per_mm.argmax() == FLOWERING, per_mm


def test_crop_params_stage_count_checked():
    with pytest.raises(ValueError):
        CropParams(ky_stage=(0.4, 0.4, 1.5, 0.5, 0.2))


def test_relative_yield():
    ky = [0.4, 1.5]
    assert relative_yield(np.array([10.0, 10.0]), np.array([10.0, 10.0]), ky) == pytest.approx(1.0)
    assert relative_yield(np.array([5.0, 10.0]), np.array([10.0, 10.0]), ky) == pytest.approx(0.8)
    assert relative_yield(np.array([10.0, 0.0]), np.array([10.0, 10.0]), ky) == 0.0


# ---------------------------------------------------------------- env
def test_gym_env_checker(bank):
    from gymnasium.utils.env_checker import check_env

    env = IrrigationScheduleEnv(EnvConfig(), bank)
    check_env(env, skip_render_check=True)


def test_determinism_and_constraints(bank):
    cfg = EnvConfig(years=(2015, 2019))
    env, opt = eval_env(cfg, bank, 2)
    a = run_season(RandomPolicy(0), env, opt)
    b = run_season(RandomPolicy(0), env, opt)
    np.testing.assert_allclose(a["return_rs_ha"], b["return_rs_ha"])


def test_hours_respect_limits(bank):
    env = IrrigationVecEnv(32, EnvConfig(years=(2015, 2019)), bank, seed=3)
    obs = env.reset()
    for _ in range(30):
        act = np.full((env.n, env.cfg.z_max), env.k - 1)  # always ask for the max level
        maxh = env.max_hours_today()
        cap = env.n_sim * env._row(env.power)
        obs, r, done, info = env.step(act)
        h = info["hours"]
        assert np.all(h <= maxh + 1e-9)
        assert np.all(h.sum(1) <= cap + 1e-9)
        assert np.all(h[~env.valid] == 0)


def test_policies_ordered_sensibly(bank):
    env, opt = eval_env(EnvConfig(years=(2015, 2019), sites=["karimnagar"]), bank, 2)
    none = run_season(NoIrrigation(), env, opt)
    fao = run_season(FAO56Checkbook(0.6), env, opt)
    assert np.mean(none["rel_yield"]) < 0.2  # rabi needs irrigation
    assert np.mean(fao["rel_yield"]) > 0.85
    assert 3500 < np.mean(fao["water_m3_ha"]) < 6000  # ~350-600 mm for rabi maize
