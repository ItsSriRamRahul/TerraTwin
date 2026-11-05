"""Synthetic field layers and irrigation-zone maps.

Ported from the ``generate_soil_moisture_map()`` prototype in
``notebooks/DigitalTwin.ipynb``. Changes from the prototype:

* randomness comes from a caller-supplied ``np.random.Generator`` (seeded, reproducible);
* the generator works for any layer (moisture, TAW, nitrogen, pest), not just moisture;
* noise smoothing pads edges instead of wrapping around with ``np.roll``;
* ``generate_zone_map`` splits a field into irrigation zones (one pump per zone).

Arrays are indexed ``[row, col]``, so their shape is ``(H, W)``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

__all__ = [
    "generate_layer",
    "generate_soil_moisture_map",
    "generate_zone_map",
    "zone_mean",
]


def _smooth(a: np.ndarray, iters: int) -> np.ndarray:
    """Five-point averaging with edge padding (no wrap-around)."""
    for _ in range(iters):
        p = np.pad(a, 1, mode="edge")
        a = (p[1:-1, 1:-1] + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 5.0
    return a


def generate_layer(
    shape: tuple[int, int],
    rng: np.random.Generator,
    *,
    base: float,
    blob_strength: float,
    n_blobs: int = 5,
    blob_sigma: tuple[float, float] | None = None,
    blob_sign: float = 1.0,
    noise_std: float = 3.0,
    smooth_iters: int = 5,
    clip: tuple[float, float] | None = None,
) -> np.ndarray:
    """Generate a spatially correlated field layer.

    The layer is ``base`` plus ``n_blobs`` rotated anisotropic Gaussian blobs,
    plus smoothed Gaussian noise, optionally clipped.

    Args:
        shape: ``(H, W)`` grid size in cells.
        rng: NumPy random generator (pass a seeded one for reproducibility).
        base: Uniform background value.
        blob_strength: Peak amplitude of a blob; each blob is scaled by U(0.4, 1).
        n_blobs: Number of blobs.
        blob_sigma: ``(min, max)`` blob spread in cells. Defaults to 5–25 % of the
            smaller grid side (5–25 cells on a 100×100 grid, as in the prototype).
        blob_sign: +1 for bumps (wet patches), -1 for dips, 0 for random per blob.
        noise_std: Std of the noise before smoothing.
        smooth_iters: Number of 5-point smoothing passes applied to the noise.
        clip: Optional ``(lo, hi)`` bounds.

    Returns:
        ``float64`` array of shape ``(H, W)``.
    """
    h, w = shape
    if h <= 0 or w <= 0:
        raise ValueError(f"shape must be positive, got {shape}")
    if blob_sigma is None:
        side = min(h, w)
        blob_sigma = (0.05 * side, 0.25 * side)

    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    layer = np.full((h, w), float(base))

    for _ in range(n_blobs):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        sx, sy = rng.uniform(*blob_sigma), rng.uniform(*blob_sigma)
        theta = rng.uniform(0, 2 * np.pi)
        amp = blob_strength * rng.uniform(0.4, 1.0)
        sign = blob_sign if blob_sign != 0 else rng.choice([-1.0, 1.0])

        dx, dy = xx - cx, yy - cy
        xr = dx * np.cos(theta) + dy * np.sin(theta)
        yr = -dx * np.sin(theta) + dy * np.cos(theta)
        layer += sign * amp * np.exp(-(xr**2 / (2 * sx**2) + yr**2 / (2 * sy**2)))

    if noise_std > 0:
        layer += _smooth(rng.normal(0.0, noise_std, (h, w)), smooth_iters)

    if clip is not None:
        layer = np.clip(layer, *clip)
    return layer


def generate_soil_moisture_map(
    rng: np.random.Generator,
    x: int = 100,
    y: int = 100,
    base_moisture: float = 35,
    wet_strength: float = 40,
    noise_std: float = 3,
    num_wet_regions: int = 5,
) -> np.ndarray:
    """Soil-moisture map in percent [0, 100]; same parameters as the notebook prototype."""
    return generate_layer(
        (y, x),
        rng,
        base=base_moisture,
        blob_strength=wet_strength,
        n_blobs=num_wet_regions,
        blob_sigma=(5, 25),
        noise_std=noise_std,
        clip=(0.0, 100.0),
    )


def generate_zone_map(
    shape: tuple[int, int],
    n_zones: int,
    rng: np.random.Generator,
    method: Literal["voronoi", "strips"] = "voronoi",
) -> np.ndarray:
    """Split a field into ``n_zones`` irrigation zones.

    Each zone is one pump's command area. Every zone is guaranteed to be non-empty.

    * ``"voronoi"``: irregular plots around random seed cells (fields of uneven shape).
    * ``"strips"``: contiguous column strips of random width (drip sub-mains laid
      along rows).

    Returns:
        ``int16`` array of shape ``(H, W)`` with values in ``[0, n_zones)``.
    """
    h, w = shape
    if not 1 <= n_zones <= h * w:
        raise ValueError(f"n_zones must be in [1, {h * w}], got {n_zones}")

    if method == "voronoi":
        seeds = rng.choice(h * w, size=n_zones, replace=False)
        sy, sx = np.divmod(seeds, w)
        yy, xx = np.mgrid[0:h, 0:w]
        d2 = (yy[None] - sy[:, None, None]) ** 2 + (xx[None] - sx[:, None, None]) ** 2
        # Each seed cell is at distance 0 from its own seed, so no zone is empty.
        return np.argmin(d2, axis=0).astype(np.int16)

    if method == "strips":
        if n_zones > w:
            raise ValueError(f"strips needs n_zones <= W ({w}), got {n_zones}")
        # Random cut points between columns; distinct cuts → every strip >= 1 column.
        cuts = np.sort(rng.choice(np.arange(1, w), size=n_zones - 1, replace=False))
        col_zone = np.searchsorted(cuts, np.arange(w), side="right")
        return np.broadcast_to(col_zone, (h, w)).astype(np.int16)

    raise ValueError(f"unknown method {method!r}")


def zone_mean(layer: np.ndarray, zone_id: np.ndarray, n_zones: int) -> np.ndarray:
    """Mean of ``layer`` over each zone; cells with ``zone_id < 0`` are ignored."""
    valid = zone_id >= 0
    z = zone_id[valid].astype(np.int64)
    sums = np.bincount(z, weights=layer[valid], minlength=n_zones)
    counts = np.bincount(z, minlength=n_zones)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / counts
