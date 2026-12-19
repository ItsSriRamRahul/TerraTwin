"""Nitrogen fertigation (v2): soil mineral N per zone, crop uptake, leaching, N stress.

One mineral-N pool per zone (kg N/ha, mean over the zone's cells). Each day:

    pool += mineralisation + fertigation dose          (dose only on days the pump runs)
    uptake = min(demand_d, access · pool)              demand_d = U_total · ETc_d / Σ ETc_season
    pool -= uptake
    leach = pool · min(1, DP / water_in)               DP = deep percolation, water_in = irrigation + rain
    pool -= leach

N stress is the same additive form as the water loss (FAO-33 style): a daily share of the
season's relative yield, ky_N · (demand_d − uptake_d) / U_total. The terminal correction in the
env turns the season total into the multiplicative product with the water factor.

The function uses only ``+ − ·``, ``minimum`` on same-shape arrays and ``.clip(lo, hi)``, so the
NumPy env and the GPU (torch) env call it unchanged and their results match.

Parameters marked *assumption* are not from a source yet; see docs/plans/rl-v1-irrigation.md, Phase 6.
"""

from __future__ import annotations

from dataclasses import dataclass

UREA_N_FRACTION = 0.46  # kg N per kg urea (46 % N, standard grade)


@dataclass(frozen=True)
class NParams:
    levels: tuple[float, ...] = (0.0, 20.0, 40.0, 60.0)  # kg N/ha per fertigation application
    u_total: float = 200.0  # seasonal crop N demand, kg N/ha (assumption; maize ~20 kg N per t grain)
    init_n: float = 30.0  # mineral N in the root zone at sowing, kg N/ha (assumption; soil test would set it)
    mineral: float = 0.5  # net mineralisation, kg N/ha/day (assumption)
    access: float = 0.5  # share of the pool roots can take up in a day (assumption)
    ky_n: float = 1.0  # yield loss per unit of N shortfall (assumption; 1 = linear)


def n_day(xp, pool, dose, demand_share, valid, dp_mm, water_in, p: NParams):
    """One day of the zone N balance.

    ``xp`` is ``numpy`` or ``torch``. Shapes: pool, dose, valid, dp_mm, water_in are (N, Z);
    demand_share is (N, 1). Returns (pool, uptake, leach, loss_share), all (N, Z).
    """
    pool1 = (pool + p.mineral * valid + dose) * valid
    demand = p.u_total * demand_share * valid
    up = xp.minimum(demand, p.access * pool1)
    pool2 = pool1 - up
    # drainage below 1e-6 mm is float noise (exactly 0 in NumPy, ~1e-9 in float32): ignore it,
    # otherwise a dry zone's ratio of two noise terms leaches its whole pool
    dp_eff = (dp_mm - 1e-6).clip(0.0, float("inf"))
    frac = (dp_eff / water_in.clip(1e-6, float("inf"))).clip(0.0, 1.0)
    leach = pool2 * frac
    pool3 = pool2 - leach
    loss = p.ky_n * (demand - up) / p.u_total
    return pool3, up, leach, loss


def n_rel_factor(n_up_cum, p: NParams):
    """Relative yield from N supply at harvest (1 = no N shortfall), per zone."""
    return (1.0 - p.ky_n * (1.0 - n_up_cum / p.u_total)).clip(0.0, 1.0)
