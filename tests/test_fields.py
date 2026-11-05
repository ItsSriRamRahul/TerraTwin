import numpy as np
import pytest

from terratwin.twin.fields import (
    generate_layer,
    generate_soil_moisture_map,
    generate_zone_map,
    zone_mean,
)


def rng(seed=0):
    return np.random.default_rng(seed)


class TestLayer:
    def test_shape_and_dtype(self):
        a = generate_layer((40, 60), rng(), base=10, blob_strength=5)
        assert a.shape == (40, 60)
        assert a.dtype == np.float64

    def test_deterministic_with_seed(self):
        a = generate_layer((30, 30), rng(1), base=0, blob_strength=1)
        b = generate_layer((30, 30), rng(1), base=0, blob_strength=1)
        c = generate_layer((30, 30), rng(2), base=0, blob_strength=1)
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)

    def test_clip(self):
        a = generate_layer((50, 50), rng(), base=90, blob_strength=50, n_blobs=10, clip=(0, 100))
        assert a.min() >= 0 and a.max() <= 100

    def test_no_blobs_no_noise_is_flat(self):
        a = generate_layer((10, 10), rng(), base=7, blob_strength=3, n_blobs=0, noise_std=0)
        np.testing.assert_array_equal(a, 7.0)

    def test_negative_blobs_lower_the_field(self):
        a = generate_layer((50, 50), rng(), base=100, blob_strength=30, blob_sign=-1, noise_std=0)
        assert a.max() <= 100 + 1e-9 and a.min() < 100

    def test_bad_shape(self):
        with pytest.raises(ValueError):
            generate_layer((0, 5), rng(), base=0, blob_strength=1)


def test_smooth_no_wraparound():
    from terratwin.twin.fields import _smooth

    a = np.zeros((10, 10))
    a[:, 0] = 1.0
    s = _smooth(a, 1)
    assert np.all(s[:, -1] == 0.0)


def test_soil_moisture_map_matches_prototype_contract():
    m = generate_soil_moisture_map(rng(), noise_std=4, num_wet_regions=10)
    assert m.shape == (100, 100)
    assert 0 <= m.min() and m.max() <= 100


@pytest.mark.parametrize("method", ["voronoi", "strips"])
@pytest.mark.parametrize("n_zones", [1, 2, 4, 8])
def test_zone_map_covers_all_zones(method, n_zones):
    z = generate_zone_map((30, 40), n_zones, rng(n_zones), method=method)
    assert z.shape == (30, 40)
    assert z.dtype == np.int16
    assert set(np.unique(z)) == set(range(n_zones))


def test_strips_are_contiguous_columns():
    z = generate_zone_map((10, 20), 4, rng(), method="strips")
    assert np.all(z == z[0])  # same in every row
    assert np.all(np.diff(z[0]) >= 0)  # non-decreasing left → right


def test_zone_map_deterministic():
    a = generate_zone_map((25, 25), 5, rng(3))
    b = generate_zone_map((25, 25), 5, rng(3))
    np.testing.assert_array_equal(a, b)


def test_zone_map_errors():
    with pytest.raises(ValueError):
        generate_zone_map((5, 5), 0, rng())
    with pytest.raises(ValueError):
        generate_zone_map((5, 5), 6, rng(), method="strips")
    with pytest.raises(ValueError):
        generate_zone_map((5, 5), 2, rng(), method="hexes")


def test_zone_mean():
    layer = np.array([[1.0, 2.0], [3.0, 4.0]])
    zid = np.array([[0, 0], [1, -1]], dtype=np.int16)
    np.testing.assert_allclose(zone_mean(layer, zid, 2), [1.5, 3.0])
