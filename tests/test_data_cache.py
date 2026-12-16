"""Cached processed data (Phase 3 D6): weather bank, farm pool, and the frozen test manifest."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from terratwin.envs.irrigation import EnvConfig
from terratwin.envs.irrigation_torch import TorchIrrigationVecEnv
from terratwin.twin.weather import WeatherBank

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    monkeypatch.setenv("TERRATWIN_CACHE_DIR", str(tmp_path))
    return tmp_path


def test_weather_bank_cache_matches_fresh_build(cache_root):
    fresh = WeatherBank.load(cache=False)
    first = WeatherBank.load()  # writes the cache
    assert list(cache_root.rglob("weather_bank_*.npz"))
    second = WeatherBank.load()  # reads it back
    for b in (first, second):
        np.testing.assert_array_equal(b.rain, fresh.rain)
        np.testing.assert_array_equal(b.et0, fresh.et0)
        np.testing.assert_array_equal(b.site, fresh.site)
        np.testing.assert_array_equal(b.year, fresh.year)
        assert b.site_names == fresh.site_names


def test_farm_pool_cache_is_reused_and_identical(cache_root):
    cfg = EnvConfig()
    a = TorchIrrigationVecEnv(8, cfg, device="cpu", seed=3, pool_size=32)
    files = list((cache_root / "farm_pools").glob("farms_3_32_*.npz"))
    assert len(files) == 1
    b = TorchIrrigationVecEnv(8, cfg, device="cpu", seed=3, pool_size=32)  # loads from the cache
    assert list((cache_root / "farm_pools").glob("farms_3_32_*.npz")) == files
    for k in a.pool:
        assert a.pool[k].dtype == b.pool[k].dtype, k
        assert bool((a.pool[k] == b.pool[k]).all()), k


def test_farm_pool_cache_key_changes_with_farm_ranges(cache_root):
    from terratwin.twin.params import FarmRanges

    TorchIrrigationVecEnv(8, EnvConfig(), device="cpu", seed=3, pool_size=16)
    cfg2 = EnvConfig(farm=FarmRanges(n_zones=(2, 4)))
    TorchIrrigationVecEnv(8, cfg2, device="cpu", seed=3, pool_size=16)
    assert len(list((cache_root / "farm_pools").glob("farms_3_16_*.npz"))) == 2


def test_manifest_matches_bank_and_farm_count():
    from audit_mix import MANIFEST, N_FARM_SEEDS, drought_flags

    man = yaml.safe_load(MANIFEST.read_text())
    bank = WeatherBank.load()
    sub = bank.subset(tuple(man["years"]), man["sites"])
    assert len(man["seasons"]) == sub.n
    listed = {(s["site"], s["sowing_year"]) for s in man["seasons"]}
    got = {(sub.site_names[sub.site[i]], int(sub.year[i])) for i in range(sub.n)}
    assert listed == got
    assert man["farm_seasons"] == sub.n * N_FARM_SEEDS == 1000
    assert sum(s["drought"] for s in man["seasons"]) == max(1, int(0.2 * sub.n))


def test_drought_flags_pick_driest():
    from audit_mix import drought_flags

    rain = np.array([300.0, 50.0, 200.0, 10.0, 400.0, 150.0, 90.0, 260.0, 500.0, 120.0])
    flags = drought_flags(rain)
    assert flags.sum() == 2
    assert set(np.flatnonzero(flags)) == {3, 1}
