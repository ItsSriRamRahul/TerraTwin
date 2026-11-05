import numpy as np
import pytest

from terratwin.twin.et0 import et0_pm, extraterrestrial_radiation, sat_vp


def test_sat_vp_table():
    # FAO-56 Annex 2, Table 2.3
    assert sat_vp(20.0) == pytest.approx(2.338, abs=1e-3)
    assert sat_vp(35.0) == pytest.approx(5.624, abs=2e-3)


def test_ra_example_18():
    # FAO-56 Example 18 intermediate: Brussels 50°48'N, doy 187 -> Ra = 41.09
    assert extraterrestrial_radiation(50.8, 187) == pytest.approx(41.09, abs=0.1)


def test_et0_example_18_brussels():
    # FAO-56 Example 18: Brussels, 50°48'N, 100 m, 6 July (doy 187)
    # Tmax 21.5, Tmin 12.3, ea 1.409 kPa, u2 2.078 m/s, Rs 22.07 MJ -> ET0 = 3.9 mm/day
    et0 = et0_pm(21.5, 12.3, 1.409, 2.078, 22.07, 50.8, 100.0, 187)
    assert et0 == pytest.approx(3.9, abs=0.05)


def test_vectorised():
    t = np.array([25.0, 30.0, 35.0])
    out = et0_pm(t, t - 12, 1.5, 2.0, 20.0, 18.4, 250.0, np.array([10, 60, 90]))
    assert out.shape == (3,)
    assert np.all(np.diff(out) > 0)  # hotter, later in spring -> higher ET0
