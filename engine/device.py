"""Torch device autodetection with lazy import and functional verification.

`torch.cuda.is_available()` alone is not trustworthy: on an old GPU (e.g. a
GTX 1080 Ti with a wheel built for newer architectures) it can return True
while every kernel launch raises. We therefore run a tiny conv2d on the
candidate device and only accept devices where it actually executes.
Results are cached in module globals; torch is imported lazily.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("leica")

_DEVICE: str | None = None      # cached get_device() result
_TORCH_OK: bool | None = None   # cached torch_available() result


def _tiny_conv_ok(torch: Any, device: str) -> bool:
    """Run a tiny conv2d on ``device``; True only if the kernel really runs."""
    try:
        x = torch.randn(1, 3, 8, 8, device=device)
        w = torch.randn(4, 3, 3, 3, device=device)
        y = torch.nn.functional.conv2d(x, w, padding=1)
        float(y.float().sum().item())  # forces execution / device sync
        return True
    except Exception as exc:
        logger.warning("device %r failed conv2d verification: %s", device, exc)
        return False


def torch_available() -> bool:
    """True if torch is importable AND functional (tiny CPU op runs). Cached."""
    global _TORCH_OK
    if _TORCH_OK is not None:
        return _TORCH_OK
    try:
        import torch
    except Exception as exc:
        logger.info("torch not importable: %s", exc)
        _TORCH_OK = False
        return False
    _TORCH_OK = _tiny_conv_ok(torch, "cpu")
    return _TORCH_OK


def get_device() -> str:
    """Best functional torch device: "cuda" | "mps" | "cpu". Cached."""
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    device = "cpu"
    if torch_available():
        import torch

        try:
            mps = getattr(torch.backends, "mps", None)
            if torch.cuda.is_available() and _tiny_conv_ok(torch, "cuda"):
                device = "cuda"
            elif mps is not None and mps.is_available() and _tiny_conv_ok(torch, "mps"):
                device = "mps"
        except Exception as exc:
            logger.warning("device probing failed, falling back to cpu: %s", exc)
            device = "cpu"
    _DEVICE = device
    logger.info("selected torch device: %s", device)
    return device
