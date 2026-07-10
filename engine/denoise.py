"""Low-light denoising: SCUNet (torch, tiled) with a classical NLM fallback.

Neural path: SCUNet ``scunet_color_real_psnr`` weights, processed in 512px
tiles with 64px feathered overlap, fp32, on the best functional device.
Every failure (torch missing, weights missing, arch missing, load mismatch,
CUDA error) degrades to ``cv2.fastNlMeansDenoisingColored``.

The final output is a sigma-proportional blend with the original so clean
images are never over-smoothed (full denoise only from sigma >= 0.02).
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from engine import device as device_mod

logger = logging.getLogger("leica")

_SIGMA_FLOOR = 0.006        # below this the image is considered clean
_FULL_BLEND_SIGMA = 0.02    # sigma at which the denoised result is used fully
_TILE = 512
_OVERLAP = 64
_PAD_MULTIPLE = 64          # SCUNet downsamples 3x by 2 + window size 8

_cache: dict[str, Any] = {}  # {"model": nn.Module, "device": str} once loaded


def _load_scunet(torch: Any) -> Any:
    """Load and cache the SCUNet model on the selected device (raises on failure)."""
    if "model" in _cache:
        return _cache["model"]
    from models.download import ensure_weights
    from models.scunet_arch import SCUNet  # vendored architecture

    weights = ensure_weights("scunet_color_real_psnr.pth")
    model = SCUNet(in_nc=3, config=[4, 4, 4, 4, 4, 4, 4], dim=64)
    state = torch.load(str(weights), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    dev = device_mod.get_device()
    model = model.to(dev)
    _cache["model"] = model
    _cache["device"] = dev
    logger.info("SCUNet loaded on %s", dev)
    return model


def _feather(h: int, w: int) -> np.ndarray:
    """HxWx1 float32 blend window: linear ramps over the overlap band, never 0."""

    def ramp(n: int) -> np.ndarray:
        win = np.ones(n, dtype=np.float32)
        k = min(_OVERLAP, max(n // 2, 1))
        up = (np.arange(k, dtype=np.float32) + 1.0) / (k + 1.0)
        win[:k] = up
        win[n - k:] = up[::-1]
        return win

    return (ramp(h)[:, None] * ramp(w)[None, :])[:, :, None]


def _scunet_pass(torch: Any, img: np.ndarray) -> np.ndarray:
    """Full-image SCUNet inference via tiled, feather-blended passes.

    ``img`` is BGR uint8; returns BGR uint8. SCUNet expects RGB float [0,1] NCHW.
    """
    model = _load_scunet(torch)
    dev = _cache["device"]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    height, width = rgb.shape[:2]
    acc = np.zeros((height, width, 3), dtype=np.float32)
    wacc = np.zeros((height, width, 1), dtype=np.float32)
    step = _TILE - _OVERLAP

    with torch.no_grad():
        for y0 in range(0, height, step):
            y1 = min(y0 + _TILE, height)
            for x0 in range(0, width, step):
                x1 = min(x0 + _TILE, width)
                tile = rgb[y0:y1, x0:x1]
                th, tw = tile.shape[:2]
                # Reflect-pad to the model's stride multiple, crop back after.
                ph = (-th) % _PAD_MULTIPLE
                pw = (-tw) % _PAD_MULTIPLE
                if ph or pw:
                    tile = cv2.copyMakeBorder(tile, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
                ten = torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 0, 1)))
                ten = ten.unsqueeze(0).to(dev)
                out = model(ten)[0].clamp_(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
                out = out[:th, :tw]
                win = _feather(th, tw)
                acc[y0:y1, x0:x1] += out * win
                wacc[y0:y1, x0:x1] += win
                if y1 >= height and x1 >= width:
                    break

    merged = acc / np.maximum(wacc, 1e-6)
    bgr = cv2.cvtColor(np.clip(merged, 0.0, 1.0), cv2.COLOR_RGB2BGR)
    return np.clip(np.round(bgr * 255.0), 0, 255).astype(np.uint8)


def _classical_pass(img: np.ndarray, sigma: float) -> np.ndarray:
    """cv2.fastNlMeansDenoisingColored tuned by the estimated sigma (BGR uint8)."""
    h = float(np.clip(sigma * 255.0 * 0.9, 3.0, 20.0))
    return cv2.fastNlMeansDenoisingColored(img, None, h, h * 1.2, 7, 21)


def denoise(img: np.ndarray, sigma: float, strength: float = 1.0) -> tuple[np.ndarray, dict]:
    """Denoise a BGR uint8 image based on its estimated noise ``sigma`` ([0,1] scale).

    Returns (new image, log). Clean images (sigma < 0.006) or strength <= 0
    return an untouched copy with ``{"applied": False}``.
    """
    if sigma < _SIGMA_FLOOR or strength <= 0.0:
        return img.copy(), {"applied": False, "sigma": round(float(sigma), 5)}

    method = "nlm"
    den: np.ndarray | None = None
    if device_mod.torch_available():
        try:
            import torch

            den = _scunet_pass(torch, img)
            method = "scunet"
        except Exception:
            logger.warning("SCUNet path failed; using classical NLM", exc_info=True)
            den = None
    if den is None:
        den = _classical_pass(img, sigma)

    # Contract: min(1, sigma/0.02) * strength — strength must scale the final
    # blend linearly even for very noisy images, or the slider becomes a dead
    # control exactly on the high-ISO shots it exists for.
    blend = float(min(1.0, min(1.0, sigma / _FULL_BLEND_SIGMA) * strength))
    out_f = img.astype(np.float32) * (1.0 - blend) + den.astype(np.float32) * blend
    out = np.clip(np.round(out_f), 0, 255).astype(np.uint8)
    log = {
        "applied": True,
        "method": method,
        "sigma": round(float(sigma), 5),
        "blend": round(blend, 3),
    }
    logger.debug("denoise: %s", log)
    return out, log
