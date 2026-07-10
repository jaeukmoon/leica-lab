"""Automatic white balance for leica-lab.

The illuminant is estimated with the gray-edge hypothesis (order-1 gradients,
Minkowski norm p=6, sigma=1 pre-smoothing), computed on the LINEAR-light image
so the resulting per-channel gains are von Kries scalings consistent with how
they are applied. Optional face boxes anchor the correction to the canonical
skin locus in YCrCb; face-derived gains are blended 50/50 with gray-edge.
Gains are capped to [0.7, 1.4] and applied in linear light
(sRGB de-gamma -> gains -> re-gamma).

YCrCb convention in this module: uint8 ranges (OpenCV BT.601 full range),
i.e. Y/Cr/Cb in [0, 255] with Cr/Cb offset by 128.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger("leica")

_GAIN_MIN = 0.7
_GAIN_MAX = 1.4
_MINKOWSKI_P = 6.0
_EST_MAX_SIDE = 1024  # gray-edge estimation runs on a downscaled copy

# Canonical skin locus in uint8 YCrCb.
_TARGET_CR = 150.0
_TARGET_CB = 105.0
# OpenCV BT.601 YCrCb (uint8 convention):
#   Y  = 0.299 R + 0.587 G + 0.114 B
#   Cr = 0.713 (R - Y) + 128,  Cb = 0.564 (B - Y) + 128
_KR, _KB = 0.299, 0.114
_KCR, _KCB = 0.713, 0.564


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB float32 [0,1] -> linear light [0,1] (IEC 61966-2-1 EOTF)."""
    srgb = np.clip(srgb, 0.0, 1.0)
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)


def _linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear light -> sRGB float32 [0,1] (inverse sRGB EOTF)."""
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * linear ** (1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def _gray_edge_gains(linear_bgr: np.ndarray) -> tuple[float, float]:
    """Gray-edge illuminant estimate (order 1, p=6, sigma=1) on linear BGR [0,1].

    Returns (gain_r, gain_b), normalized so the green gain is 1.
    """
    h, w = linear_bgr.shape[:2]
    long_side = max(h, w)
    if long_side > _EST_MAX_SIDE:
        scale = _EST_MAX_SIDE / long_side
        linear_bgr = cv2.resize(
            linear_bgr,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    smoothed = cv2.GaussianBlur(linear_bgr, (0, 0), 1.0)
    est = np.empty(3, dtype=np.float64)
    for ch in range(3):  # BGR channel order
        gx = cv2.Sobel(smoothed[:, :, ch], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smoothed[:, :, ch], cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx.astype(np.float64) ** 2 + gy.astype(np.float64) ** 2)
        est[ch] = np.mean(mag ** _MINKOWSKI_P) ** (1.0 / _MINKOWSKI_P)
    est = np.maximum(est, 1e-8)
    e_b, e_g, e_r = est
    return float(e_g / e_r), float(e_g / e_b)


def _face_skin_gains(
    img: np.ndarray, face_boxes: list[tuple[int, int, int, int]]
) -> tuple[float, float] | None:
    """Linear-light gains that move the mean face-skin chroma toward the
    canonical skin locus (Cr ~ 150, Cb ~ 105 in uint8 YCrCb).

    Chroma means are taken over the central 60% of each box on the sRGB uint8
    image; the resulting sRGB-domain gains are converted to linear-light gains
    with the first-order relation g_linear ~= g_srgb ** 2.4.
    """
    h, w = img.shape[:2]
    pixels: list[np.ndarray] = []
    for x, y, bw, bh in face_boxes:
        x0 = max(0, int(round(x + 0.2 * bw)))
        y0 = max(0, int(round(y + 0.2 * bh)))
        x1 = min(w, int(round(x + 0.8 * bw)))
        y1 = min(h, int(round(y + 0.8 * bh)))
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            pixels.append(img[y0:y1, x0:x1].reshape(-1, 3))
    if not pixels:
        return None
    bgr = np.concatenate(pixels, axis=0).astype(np.float64)
    b_mean, g_mean, r_mean = (float(v) for v in bgr.mean(axis=0))
    if r_mean < 1.0 or b_mean < 1.0:
        return None  # degenerate (near-black) face region
    y_mean = _KR * r_mean + (1.0 - _KR - _KB) * g_mean + _KB * b_mean
    cr_mean = _KCR * (r_mean - y_mean) + 128.0
    cb_mean = _KCB * (b_mean - y_mean) + 128.0
    # R/B shifts that land the mean chroma on the target locus; the (1 - k)
    # factor accounts for the channel's own contribution to Y.
    delta_r = (_TARGET_CR - cr_mean) / (_KCR * (1.0 - _KR))
    delta_b = (_TARGET_CB - cb_mean) / (_KCB * (1.0 - _KB))
    gain_r_srgb = (r_mean + delta_r) / r_mean
    gain_b_srgb = (b_mean + delta_b) / b_mean
    if gain_r_srgb <= 0.0 or gain_b_srgb <= 0.0:
        return None
    return float(gain_r_srgb ** 2.4), float(gain_b_srgb ** 2.4)


def auto_wb(
    img: np.ndarray,
    face_boxes: list[tuple[int, int, int, int]] | None = None,
    strength: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Automatic white balance on a BGR uint8 image.

    Gray-edge illuminant estimate, optionally blended 50/50 with face-skin
    anchoring; gains are capped to [0.7, 1.4], scaled linearly by ``strength``
    and applied in linear light.

    Args:
        img: BGR uint8 image (not mutated).
        face_boxes: optional (x, y, w, h) face boxes for skin anchoring.
        strength: linear scale of the correction; 0 disables.

    Returns:
        (new BGR uint8 image, edit log {"gain_r", "gain_b", "used_face"}).
    """
    strength = max(0.0, float(strength))
    if strength == 0.0:
        return img.copy(), {"gain_r": 1.0, "gain_b": 1.0, "used_face": False}

    srgb = img.astype(np.float32) / 255.0
    linear = _srgb_to_linear(srgb)

    gain_r, gain_b = _gray_edge_gains(linear)

    used_face = False
    if face_boxes:
        face_gains = _face_skin_gains(img, face_boxes)
        if face_gains is not None:
            gain_r = 0.5 * gain_r + 0.5 * face_gains[0]
            gain_b = 0.5 * gain_b + 0.5 * face_gains[1]
            used_face = True

    # Cap the full-strength correction, then scale the adjustment linearly
    # with `strength` (re-clip as a safety net for strength > 1).
    gain_r = float(np.clip(gain_r, _GAIN_MIN, _GAIN_MAX))
    gain_b = float(np.clip(gain_b, _GAIN_MIN, _GAIN_MAX))
    gain_r = float(np.clip(1.0 + (gain_r - 1.0) * strength, _GAIN_MIN, _GAIN_MAX))
    gain_b = float(np.clip(1.0 + (gain_b - 1.0) * strength, _GAIN_MIN, _GAIN_MAX))

    # Apply in linear light: de-gamma already done -> gains -> re-gamma.
    linear[:, :, 2] *= gain_r  # R channel (BGR layout)
    linear[:, :, 0] *= gain_b  # B channel
    out_srgb = _linear_to_srgb(linear)
    out = np.clip(np.round(out_srgb * 255.0), 0, 255).astype(np.uint8)

    log = {
        "gain_r": round(gain_r, 4),
        "gain_b": round(gain_b, 4),
        "used_face": used_face,
    }
    logger.debug("auto_wb: %s", log)
    return out, log
