"""FAO-56 Penman–Monteith reference evapotranspiration (daily).

Allen, R.G. et al. (1998) *Crop evapotranspiration*, FAO Irrigation and Drainage
Paper 56, Chapter 3. Equation numbers refer to that paper. All functions are
vectorised over NumPy arrays.
"""

from __future__ import annotations

import numpy as np

SIGMA = 4.903e-9  # Stefan–Boltzmann, MJ K-4 m-2 day-1
GSC = 0.0820  # solar constant, MJ m-2 min-1


def sat_vp(t):
    """Saturation vapour pressure e°(T), kPa (eq. 11)."""
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def ea_from_rh_mean(tmax, tmin, rh_mean):
    """Actual vapour pressure from mean relative humidity, kPa (eq. 19)."""
    return rh_mean / 100.0 * (sat_vp(tmax) + sat_vp(tmin)) / 2.0


def extraterrestrial_radiation(lat_deg, doy):
    """Ra, MJ m-2 day-1 (eqs. 21–25)."""
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi / 365 * doy)
    delta = 0.409 * np.sin(2 * np.pi / 365 * doy - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return (
        24 * 60 / np.pi * GSC * dr
        * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    )


def et0_pm(tmax, tmin, ea, u2, rs, lat_deg, elev_m, doy):
    """Daily reference ET0 (mm/day), FAO-56 eq. 6 with G = 0.

    Args:
        tmax, tmin: daily max/min air temperature, °C.
        ea: actual vapour pressure, kPa.
        u2: wind speed at 2 m, m/s.
        rs: incoming solar radiation, MJ m-2 day-1.
        lat_deg: latitude, degrees (north positive).
        elev_m: elevation above sea level, m.
        doy: day of year (1..366).
    """
    tmean = (tmax + tmin) / 2.0
    p = 101.3 * ((293 - 0.0065 * elev_m) / 293) ** 5.26  # eq. 7
    gamma = 0.665e-3 * p  # eq. 8
    es = (sat_vp(tmax) + sat_vp(tmin)) / 2.0  # eq. 12
    delta = 4098 * sat_vp(tmean) / (tmean + 237.3) ** 2  # eq. 13

    ra = extraterrestrial_radiation(lat_deg, doy)
    rso = (0.75 + 2e-5 * elev_m) * ra  # eq. 37
    rns = 0.77 * rs  # eq. 38, albedo 0.23
    rs_rso = np.clip(rs / np.maximum(rso, 1e-9), 0.0, 1.0)
    rnl = (
        SIGMA * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2
        * (0.34 - 0.14 * np.sqrt(ea))
        * (1.35 * rs_rso - 0.35)
    )  # eq. 39
    rn = rns - rnl

    num = 0.408 * delta * rn + gamma * 900 / (tmean + 273) * u2 * (es - ea)
    den = delta + gamma * (1 + 0.34 * u2)
    return np.maximum(num / den, 0.0)
