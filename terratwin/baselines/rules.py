"""Rule-based schedulers. All act on the same observation the RL policy sees.

Each policy is a callable ``policy(obs, env) -> actions (N, Z_max)`` of level indices.
``env`` is only used for static info (duration levels, rng); state comes from ``obs``.
"""

from __future__ import annotations

import numpy as np

from ..envs.irrigation import ZONE_FEATURES

F = {name: i for i, name in enumerate(ZONE_FEATURES)}


def hours_to_level(hours: np.ndarray, levels: np.ndarray, mask: np.ndarray, mode: str = "ceil") -> np.ndarray:
    """Map desired hours (N, Z) to a valid level index under ``mask`` (N, Z, K)."""
    if mode == "ceil":
        want = np.searchsorted(levels, hours - 1e-9)  # smallest level >= hours
    else:
        want = np.searchsorted(levels, hours + 1e-9) - 1  # largest level <= hours
    want = np.clip(want, 0, len(levels) - 1)
    max_valid = mask.sum(-1) - 1
    return np.minimum(want, max_valid)


# Fixed fertigation schedule for the v2 baselines: a PJTSAU-style split, 60 kg N/ha at each of
# these days after sowing (240 kg/ha total), applied on the first pumping day after each date.
N_SPLIT_DAYS = (20, 35, 50, 65)


def _hours_mask(obs, env):
    """Allowed hours levels (N, Z, kh): the no-fertigation entry of each joint action."""
    return obs["action_mask"][..., :: env.kn]


def joint_action(hour_idx, obs, env):
    """Hours-level indices → joint action indices, adding the fixed N-split schedule (v2 only)."""
    kn = env.kn
    if kn == 1:
        return hour_idx
    top = kn - 1  # largest fertigation level
    day = _day(obs)[:, None]
    events = sum((day >= d).astype(float) for d in N_SPLIT_DAYS)
    target = env.nlev[top] * events
    applied = getattr(env, "n_applied", np.zeros(hour_idx.shape))
    want = (applied < target - 1e-6) & (hour_idx > 0) & obs["zone_mask"].astype(bool)
    return hour_idx * kn + np.where(want, top, 0)


def _zone(obs, name):
    return obs["zones"][..., F[name]]


def _day(obs):
    return np.rint(obs["farm"][:, 0] * obs["farm"][:, 1] * 150).astype(int)


class NoIrrigation:
    name = "none"

    def __call__(self, obs, env):
        return np.zeros(obs["zone_mask"].shape, int)


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs, env):
        m = obs["action_mask"]
        g = self.rng.random(m.shape) * m
        return g.argmax(-1)


class FarmerFixed:
    """Common drip practice: run each pump a fixed number of hours every few days,
    stopping shortly before harvest. Hours step up with crop stage (ini/dev/mid)."""

    name = "farmer"

    def __init__(self, interval=2, hours=(2.0, 3.0, 4.0), stop_before=10):
        self.interval, self.hours, self.stop_before = interval, hours, stop_before

    def __call__(self, obs, env):
        day = _day(obs)
        T = np.rint(obs["farm"][:, 1] * 150).astype(int)
        kc = _zone(obs, "kc")[:, 0]
        h = np.where(kc < 0.5, self.hours[0], np.where(kc < 1.0, self.hours[1], self.hours[2]))
        on = (day % self.interval == 0) & (day < T - self.stop_before)
        want = np.where(on, h, 0.0)[:, None] * obs["zone_mask"]
        return joint_action(hours_to_level(want, env.levels, _hours_mask(obs, env), mode="floor"), obs, env)


class FAO56Checkbook:
    """FAO-56 scheduling: irrigate a zone when mean depletion reaches RAW (p·TAW),
    applying enough to refill it to field capacity."""

    name = "fao56"

    def __init__(self, trigger_frac=1.0, stop_before=10):
        self.trigger_frac, self.stop_before = trigger_frac, stop_before

    def __call__(self, obs, env):
        dep = _zone(obs, "dep_mean")
        p = _zone(obs, "p")
        refill_h = _zone(obs, "refill_h/8") * 8.0
        day = _day(obs)
        T = np.rint(obs["farm"][:, 1] * 150).astype(int)
        go = (dep >= self.trigger_frac * p) & (day < T - self.stop_before)[:, None]
        want = np.where(go, refill_h, 0.0) * obs["zone_mask"]
        return joint_action(hours_to_level(want, env.levels, _hours_mask(obs, env), mode="ceil"), obs, env)


class SensorThreshold:
    """Soil-sensor rule: when the drier part of the zone (p90 depletion) passes a
    threshold, run the pump for a fixed duration."""

    name = "threshold"

    def __init__(self, threshold=0.45, hours=4.0, stop_before=10):
        self.threshold, self.hours, self.stop_before = threshold, hours, stop_before

    def __call__(self, obs, env):
        dep90 = _zone(obs, "dep_p90")
        day = _day(obs)
        T = np.rint(obs["farm"][:, 1] * 150).astype(int)
        go = (dep90 >= self.threshold) & (day < T - self.stop_before)[:, None]
        want = np.where(go, self.hours, 0.0) * obs["zone_mask"]
        return joint_action(hours_to_level(want, env.levels, _hours_mask(obs, env), mode="floor"), obs, env)
