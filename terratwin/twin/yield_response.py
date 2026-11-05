"""FAO-33 yield response to water: 1 - Ya/Ym = Ky (1 - ETa/ETc), stage-wise.

Season yield is multiplicative over stages (FAO-33 / Doorenbos & Kassam 1979):

    Ya/Ym = Π_i [1 - Ky_i (1 - ΣETa_i / ΣETc_i)]

For a per-day reward we use the additive form, which is exact for a single stage
and a close lower bound on yield across stages:

    daily loss_d = Ky_d · (ETc_d - ETa_d) / ΣETc_stage(d)

The env adds a terminal correction so the season reward equals the multiplicative yield.
"""

from __future__ import annotations

import numpy as np


def stage_etc_totals(etc_daily: np.ndarray, stage_id: np.ndarray, n_stages: int) -> np.ndarray:
    """Sum potential ETc per stage. ``etc_daily``/``stage_id``: (N, T) → (N, n_stages)."""
    n = etc_daily.shape[0]
    out = np.zeros((n, n_stages))
    for s in range(n_stages):
        out[:, s] = np.where(stage_id == s, etc_daily, 0.0).sum(axis=1)
    return out


def daily_yield_loss(ky_d, etc_d, eta_d, etc_stage_total_d):
    """Additive daily share of relative yield lost (dimensionless)."""
    return ky_d * (etc_d - eta_d) / np.maximum(etc_stage_total_d, 1e-9)


def relative_yield(eta_stage: np.ndarray, etc_stage: np.ndarray, ky_stage) -> np.ndarray:
    """Multiplicative FAO-33 relative yield; stage axis is last."""
    ky = np.asarray(ky_stage, dtype=float)
    ratio = np.where(etc_stage > 0, eta_stage / np.maximum(etc_stage, 1e-9), 1.0)
    factors = np.clip(1.0 - ky * (1.0 - ratio), 0.0, 1.0)
    return np.prod(factors, axis=-1)
