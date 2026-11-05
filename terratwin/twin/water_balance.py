"""FAO-56 single-Kc daily root-zone water balance (Chapter 8), vectorised.

All arrays broadcast together; in the env they have shape ``(N, Z, C)``
(envs × zones × cells). Units are mm unless noted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WaterStep:
    dr: np.ndarray  # root-zone depletion at end of day (mm)
    eta: np.ndarray  # actual crop ET (mm)
    ks: np.ndarray  # water-stress coefficient used today
    dp: np.ndarray  # deep percolation (mm)


def stress_coefficient(dr, taw, p):
    """Ks (FAO-56 eq. 84): 1 while Dr <= RAW, then linear to 0 at Dr = TAW."""
    raw = p * taw
    ks = (taw - dr) / np.maximum((1.0 - p) * taw, 1e-9)
    return np.clip(np.where(dr <= raw, 1.0, ks), 0.0, 1.0)


def effective_rain(rain, max_infiltration):
    """Rain minus a simple runoff term: anything above ``max_infiltration`` (mm/day) runs off."""
    return np.minimum(rain, max_infiltration)


def water_balance_step(dr, taw, p, etc, rain_eff, irr_net) -> WaterStep:
    """One day of FAO-56 eq. 85.

    Args:
        dr: depletion at the start of the day (mm), 0 = field capacity.
        taw: total available water (mm) for today's root depth.
        p: depletion fraction (RAW = p · TAW).
        etc: crop ET under no stress, Kc · ET0 (mm).
        rain_eff: rain reaching the soil, after runoff (mm).
        irr_net: irrigation reaching the root zone, after efficiency and uniformity (mm).
    """
    ks = stress_coefficient(dr, taw, p)
    eta = ks * etc
    dr_new = dr - rain_eff - irr_net + eta
    dp = np.maximum(-dr_new, 0.0)
    dr_new = np.clip(dr_new, 0.0, taw)
    return WaterStep(dr=dr_new, eta=eta, ks=ks, dp=dp)


def grow_roots(dr, taw_old, taw_new, subsoil_depletion_frac):
    """When roots deepen, the newly explored soil brings its own deficit.

    ``subsoil_depletion_frac`` is the depletion fraction of the soil below the
    current root zone (0 = at field capacity).
    """
    return dr + np.maximum(taw_new - taw_old, 0.0) * subsoil_depletion_frac
