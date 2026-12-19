"""Pick the torch device for training and evaluation.

``"auto"`` prefers CUDA (GPU box), then Apple MPS (Mac), then CPU.
An explicit request (``"cuda"``, ``"mps"``, ``"cpu"``) is honoured or raises:
a silent fallback to CPU once hid a slow run, so it is an error instead.
"""

from __future__ import annotations

import torch


def available_devices() -> list[str]:
    out = ["cpu"]
    if torch.cuda.is_available():
        out.append("cuda")
    if torch.backends.mps.is_available():
        out.append("mps")
    return out


def resolve_device(pref: str = "auto") -> torch.device:
    pref = (pref or "auto").lower()
    avail = available_devices()
    if pref == "auto":
        for name in ("cuda", "mps", "cpu"):
            if name in avail:
                return torch.device(name)
    if pref not in ("cuda", "mps", "cpu"):
        raise ValueError(f"unknown device {pref!r}; use auto, cuda, mps or cpu")
    if pref not in avail:
        raise RuntimeError(f"device {pref!r} requested but not available (available: {avail})")
    return torch.device(pref)


def enable_fast_matmul(device: torch.device) -> None:
    """TF32 only exists on CUDA; setting it elsewhere is a no-op at best."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
