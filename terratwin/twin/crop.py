"""Crop parameters and daily crop curves (Kc, root depth, Ky stage).

Default values are for **rabi maize** (hybrid, ~125 days) from FAO-56 Tables 11/12/22
and FAO-33. They should be refined with PJTSAU / ANGRAU data and pilot calibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# FAO-33 yield-response stages for maize. Establishment is grouped with the vegetative period,
# as in FAO-33's maize table. As a separate stage its tiny total ETc (Kc 0.3, ~20 days) made a
# 1 mm deficit cost more yield than at flowering, which taught the policy to over-irrigate
# seedlings (see docs/results/2026-11-04-ppo-v1.md, "Early over-irrigation").
KY_STAGE_NAMES = ("vegetative", "flowering", "yield_formation", "ripening")
FLOWERING = KY_STAGE_NAMES.index("flowering")


@dataclass(frozen=True)
class CropParams:
    name: str = "maize_rabi"
    # FAO-56 stage lengths: initial, development, mid-season, late-season (days)
    stage_days: tuple[int, int, int, int] = (20, 35, 40, 30)
    kc_ini: float = 0.30
    kc_mid: float = 1.20
    kc_end: float = 0.35
    zr_ini: float = 0.20  # m, effective rooting depth at sowing
    zr_max: float = 0.90  # m, drip-irrigated maize (FAO-56 range 1.0-1.7 m, shallower under drip)
    p_base: float = 0.55  # FAO-56 Table 22, adjusted daily for ETc
    # FAO-33 stages as cumulative fraction of the season, and their Ky.
    ky_stage_end_frac: tuple[float, ...] = (0.44, 0.60, 0.80, 1.00)
    ky_stage: tuple[float, ...] = (0.4, 1.5, 0.5, 0.2)
    ym_kg_ha: float = 8000.0  # potential yield, randomised per farm

    def __post_init__(self):
        n = len(KY_STAGE_NAMES)
        if len(self.ky_stage) != n or len(self.ky_stage_end_frac) != n:
            raise ValueError(f"ky_stage and ky_stage_end_frac need {n} entries, one per KY_STAGE_NAMES")


MAIZE_RABI = CropParams()


@dataclass
class CropCurves:
    """Per-env daily crop curves, shape ``(N, T_max)`` unless noted."""

    season_len: np.ndarray  # (N,) int
    kc: np.ndarray
    zr: np.ndarray
    ky: np.ndarray
    ky_stage_id: np.ndarray  # int, 0..len(KY_STAGE_NAMES)-1; -1 after harvest
    alive: np.ndarray  # bool, day < season_len


def crop_curves(
    crop: CropParams,
    stretch: np.ndarray,
    kc_mid: np.ndarray,
    t_max: int,
) -> CropCurves:
    """Build daily curves for ``N`` envs.

    Args:
        crop: crop parameters.
        stretch: ``(N,)`` multiplier on stage lengths (variety / temperature effect).
        kc_mid: ``(N,)`` mid-season Kc (randomised around ``crop.kc_mid``).
        t_max: array length; must be >= the longest season.
    """
    stretch = np.asarray(stretch, dtype=float)
    n = stretch.shape[0]
    lens = np.rint(np.outer(stretch, crop.stage_days)).astype(int)  # (N, 4)
    ends = np.cumsum(lens, axis=1)  # end day of ini, dev, mid, late
    season_len = ends[:, 3]
    if season_len.max() > t_max:
        raise ValueError(f"season of {season_len.max()} days exceeds t_max={t_max}")

    d = np.arange(t_max)[None, :].astype(float)  # (1, T)
    e1, e2, e3, e4 = (ends[:, i : i + 1].astype(float) for i in range(4))
    kmid = np.asarray(kc_mid, dtype=float)[:, None]

    # FAO-56 piecewise-linear Kc curve
    kc = np.where(
        d < e1,
        crop.kc_ini,
        np.where(
            d < e2,
            crop.kc_ini + (kmid - crop.kc_ini) * (d - e1) / (e2 - e1),
            np.where(d < e3, kmid, kmid + (crop.kc_end - kmid) * (d - e3) / (e4 - e3)),
        ),
    )
    # Roots grow linearly until the end of the development stage
    zr = np.where(
        d < e2, crop.zr_ini + (crop.zr_max - crop.zr_ini) * d / e2, crop.zr_max
    )

    frac = d / season_len[:, None]
    bounds = np.asarray(crop.ky_stage_end_frac)
    stage_id = np.searchsorted(bounds, frac, side="right")
    alive = d < season_len[:, None]
    stage_id = np.where(alive, np.minimum(stage_id, len(bounds) - 1), -1)
    ky = np.where(alive, np.asarray(crop.ky_stage)[np.maximum(stage_id, 0)], 0.0)
    kc = np.where(alive, kc, 0.0)

    return CropCurves(
        season_len=season_len,
        kc=kc,
        zr=zr,
        ky=ky,
        ky_stage_id=stage_id.astype(np.int64),
        alive=alive,
    )


def adjusted_p(p_base: float, etc: np.ndarray) -> np.ndarray:
    """FAO-56 Table 22 footnote: p = p_base + 0.04 (5 - ETc), limited to 0.1..0.8."""
    return np.clip(p_base + 0.04 * (5.0 - etc), 0.1, 0.8)
