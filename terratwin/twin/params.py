"""Farm sampling (domain randomisation) for AP/Telangana drip farms, one pump per zone.

Every number here is a *range* to randomise over. Sources/assumptions are noted inline;
they are first guesses to be calibrated with pilot data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fields import generate_layer, generate_zone_map

# Soil water holding (mm water per m of soil) for the two dominant soil groups.
SOIL_TAW_PER_M = {
    "red_loamy": (100.0, 140.0),  # Alfisols / chalka
    "black_clay": (150.0, 200.0),  # Vertisols / regur
}


@dataclass
class FarmRanges:
    n_zones: tuple[int, int] = (2, 6)
    zone_area_ha: tuple[float, float] = (0.15, 1.2)  # clip; area is derived from pump capacity
    # Drip zones are sized to their pump: net mm/day the pump can deliver at max hours.
    # < ~8 mm/day means the zone is short of water at peak demand (tight borewells).
    design_capacity_mm_day: tuple[float, float] = (5.5, 10.0)
    soil_types: tuple[str, ...] = ("red_loamy", "black_clay")
    taw_cv_within_field: float = 0.12  # spatial variation of TAW across cells
    pump_q_m3h: tuple[float, float] = (4.0, 10.0)  # borewell submersible, hard-rock aquifer
    pump_max_hours: tuple[float, float] = (4.0, 8.0)  # borewell yield / recovery limit per day
    pump_kw: tuple[float, float] = (2.2, 3.7)  # 3-5 HP
    drip_efficiency: tuple[float, float] = (0.85, 0.95)
    emission_uniformity: tuple[float, float] = (0.85, 0.95)
    init_depletion_frac: tuple[float, float] = (0.0, 0.3)  # after pre-sowing irrigation
    subsoil_depletion_frac: tuple[float, float] = (0.2, 0.6)
    max_infiltration_mm: tuple[float, float] = (40.0, 80.0)
    ym_kg_ha: tuple[float, float] = (7000.0, 9000.0)
    season_stretch: tuple[float, float] = (0.92, 1.08)
    kc_mid: tuple[float, float] = (1.15, 1.25)
    sowing_offset_days: tuple[int, int] = (14, 60)  # 15 Oct .. 30 Nov (window starts 1 Oct)
    power_profiles: tuple[str, ...] = ("ts_24h", "ap_9h")
    simultaneous_pump_frac: tuple[float, float] = (0.5, 1.0)  # transformer / feeder limit


@dataclass
class Farm:
    """One sampled farm. Zone arrays have length ``n_zones``; cell arrays are ``(n_zones, C)``."""

    n_zones: int
    area_ha: np.ndarray
    taw_per_m: np.ndarray  # (Z, C)
    uniformity: np.ndarray  # (Z, C), mean 1 per zone
    pump_q: np.ndarray
    pump_max_h: np.ndarray
    pump_kw: np.ndarray
    efficiency: np.ndarray
    init_dep_frac: float
    subsoil_dep_frac: float
    max_infiltration: float
    ym_kg_ha: float
    stretch: float
    kc_mid: float
    sowing_offset: int
    power_profile: str
    max_simultaneous: int
    zone_map: np.ndarray = field(repr=False)


def sample_farm(rng: np.random.Generator, ranges: FarmRanges, cells_per_zone: int,
                n_zones: int | None = None, grid: int = 24) -> Farm:
    u = lambda lo_hi, size=None: rng.uniform(*lo_hi, size=size)  # noqa: E731
    z = int(n_zones if n_zones is not None else rng.integers(ranges.n_zones[0], ranges.n_zones[1] + 1))

    # Spatial field: zone partition + correlated TAW variation, then sample C cells per zone.
    zone_map = generate_zone_map((grid, grid), z, rng, method=rng.choice(["voronoi", "strips"]))
    soil = rng.choice(ranges.soil_types)
    taw_mean = u(SOIL_TAW_PER_M[soil])
    rel = generate_layer((grid, grid), rng, base=1.0, blob_strength=ranges.taw_cv_within_field * 2,
                         n_blobs=4, blob_sign=0, noise_std=ranges.taw_cv_within_field, clip=(0.6, 1.4))
    taw_cells = np.empty((z, cells_per_zone))
    for k in range(z):
        vals = rel[zone_map == k]
        taw_cells[k] = taw_mean * rng.choice(vals, size=cells_per_zone, replace=True)

    eu = u(ranges.emission_uniformity, size=z)
    unif = 1.0 + rng.normal(0.0, 1.0, size=(z, cells_per_zone)) * (1.0 - eu)[:, None]
    unif = np.clip(unif, 0.3, 1.7)
    unif /= unif.mean(axis=1, keepdims=True)

    n_sim = max(1, int(np.ceil(z * u(ranges.simultaneous_pump_frac))))
    q = u(ranges.pump_q_m3h, size=z)
    hmax = u(ranges.pump_max_hours, size=z)
    eff = u(ranges.drip_efficiency, size=z)
    cap = u(ranges.design_capacity_mm_day, size=z)
    area = np.clip(q * hmax * eff / (cap * 10.0), *ranges.zone_area_ha)
    return Farm(
        n_zones=z,
        area_ha=area,
        taw_per_m=taw_cells,
        uniformity=unif,
        pump_q=q,
        pump_max_h=hmax,
        pump_kw=u(ranges.pump_kw, size=z),
        efficiency=eff,
        init_dep_frac=float(u(ranges.init_depletion_frac)),
        subsoil_dep_frac=float(u(ranges.subsoil_depletion_frac)),
        max_infiltration=float(u(ranges.max_infiltration_mm)),
        ym_kg_ha=float(u(ranges.ym_kg_ha)),
        stretch=float(u(ranges.season_stretch)),
        kc_mid=float(u(ranges.kc_mid)),
        sowing_offset=int(rng.integers(ranges.sowing_offset_days[0], ranges.sowing_offset_days[1] + 1)),
        power_profile=str(rng.choice(ranges.power_profiles)),
        max_simultaneous=n_sim,
        zone_map=zone_map,
    )


# Farm power supply profiles: (base hours/day, P(outage on a day), outage length range in h).
# *Verify current discom policy.*
#   ts_24h: Telangana free 24 h supply, with occasional outages.
#   ap_9h:  Andhra Pradesh 9 h daytime supply, with occasional cuts.
POWER_PROFILES: dict[str, tuple[float, float, float, float]] = {
    "ts_24h": (24.0, 0.15, 2.0, 10.0),
    "ap_9h": (9.0, 0.25, 1.0, 4.0),
}


def expected_power_hours(profile: str) -> float:
    """Hours a farmer can plan on from the published schedule: base minus the mean outage."""
    base, p_cut, lo, hi = POWER_PROFILES[profile]
    return base - p_cut * 0.5 * (lo + hi)


def sample_power_hours(rng: np.random.Generator, profile: str, days: int) -> np.ndarray:
    """Realised daily hours of three-phase farm power (see ``POWER_PROFILES``)."""
    if profile not in POWER_PROFILES:
        raise ValueError(profile)
    base, p_cut, lo, hi = POWER_PROFILES[profile]
    cuts = np.where(rng.random(days) < p_cut, rng.uniform(lo, hi, size=days), 0.0)
    return np.maximum(base - cuts, 0.0)
