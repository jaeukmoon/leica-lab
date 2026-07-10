"""Adaptive tone: exposure / shadows / highlights / contrast / local contrast / vibrance.

A single composed monotone 1D curve (scipy PCHIP over control points) is applied to the
L channel of Lab only, followed by a bounded CLAHE blend (local contrast) and a
skin-protecting vibrance step. Luminance-first by design: hue is never rotated and
chroma is only touched by the explicit, bounded vibrance stage.

Lab convention in this module: cv2.cvtColor on float32 BGR input in [0, 1] returns
L in [0, 100] and a/b in [-127, 127]. L is normalized to [0, 1] for all curve math.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

if TYPE_CHECKING:
    from .analysis import ImageStats

logger = logging.getLogger("leica")

_TARGET_P50 = 0.45  # L*-domain equivalent of the contract's 0.42 gamma-luma target
_EV_MIN = -1.2
_EV_MAX = 1.6
_SHOULDER_KNEE = 0.90  # exposure soft shoulder start (protects against hard clipping)
_HL_KNEE = 0.85        # highlight soft-knee start
_TOE_INPUT = 0.05      # shadow lift peaks at this input
_TOE_END = 0.35        # shadow lift fades to zero by this input
_MAX_SHADOW_LIFT = 0.06
_CLAHE_CLIP = 1.5
_CLAHE_TILE = (8, 8)
_CLAHE_BLEND = 0.25
_MAX_VIBRANCE = 0.12
# Skin-hue box in uint8 YCrCb (Cr/Cb offset by 128 in the uint8 convention).
_SKIN_CR = (135, 175)
_SKIN_CB = (80, 125)

# Fixed control-point abscissae for the final PCHIP curve.
_CONTROL_X = np.array(
    [0.0, 0.03, 0.07, 0.12, 0.20, 0.30, 0.42, 0.55, 0.68, 0.80, 0.90, 0.96, 1.0],
    dtype=np.float64,
)


def _soft_shoulder(y: np.ndarray, knee: float = _SHOULDER_KNEE) -> np.ndarray:
    """Smoothly roll off values above `knee` toward 1.0 (C1-continuous, monotone).

    Maps [knee, inf) -> [knee, 1); slope is 1 at the knee, so values <= knee pass through.
    """
    u = np.clip((y - knee) / (1.0 - knee), 0.0, None)
    return np.where(y > knee, knee + (1.0 - knee) * u / (1.0 + u), y)


def _toe_bump(x: np.ndarray) -> np.ndarray:
    """Unit-peak shadow-lift shape: 0 at x=0 (black point kept), 1 at x=_TOE_INPUT,
    smoothly decaying to 0 by x=_TOE_END."""
    rise = np.clip(x / _TOE_INPUT, 0.0, 1.0)
    fall = np.clip((_TOE_END - x) / (_TOE_END - _TOE_INPUT), 0.0, 1.0)
    return rise * fall * fall


def _build_curve(
    stats: "ImageStats", strength: float
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compose exposure/shadow/highlight/contrast into ONE monotone curve.

    The stages are composed on a dense grid, then a PCHIP interpolant is fit over a
    fixed set of control points (PCHIP preserves monotonicity of the control data).
    Returns (lut_x, lut_y) sampled from the PCHIP curve plus the curve log fields.
    """
    p5 = float(stats.luma_p[5])
    p25 = float(stats.luma_p[25])
    p50 = max(float(stats.luma_p[50]), 1e-4)
    p75 = float(stats.luma_p[75])
    p99 = float(stats.luma_p[99])

    xs = np.linspace(0.0, 1.0, 513, dtype=np.float64)
    ys = xs.copy()

    # --- Exposure: gain moving p50 toward the target, bounded in EV ---------------
    shift = _TARGET_P50 - p50
    if shift > 0.0 and stats.clipped_high > 0.01:
        # Protect highlights: shrink the brightening proportionally to the clipped
        # fraction (fully suppressed once ~5% of pixels are clipped). Darkening
        # (shift < 0) is never reduced -- it only helps clipped highlights.
        shift *= max(0.0, 1.0 - min(1.0, (stats.clipped_high - 0.01) / 0.04))
    ev = math.log2(max((p50 + shift) / p50, 1e-6))
    ev = float(np.clip(ev, _EV_MIN, _EV_MAX)) * strength
    gain = 2.0 ** ev
    ys = _soft_shoulder(ys * gain)

    # --- Shadows: toe lift when p5 is crushed --------------------------------------
    shadow_lift = 0.0
    if p5 < 0.06:
        shadow_lift = _MAX_SHADOW_LIFT * min(1.0, (0.06 - p5) / 0.06) * strength
        ys = ys + shadow_lift * _toe_bump(xs)

    # --- Highlights: soft-knee compression above _HL_KNEE (roll-off, no hard clip) --
    highlight_comp = 0.0
    if p99 > 0.97:
        c = 0.35 * min(1.0, (p99 - 0.97) / 0.03) * strength
        c = min(c, 0.45)  # keep t*(1 - c*t) monotone (requires c < 0.5)
        t = np.clip((ys - _HL_KNEE) / (1.0 - _HL_KNEE), 0.0, 1.0)
        ys = np.where(ys > _HL_KNEE, _HL_KNEE + (1.0 - _HL_KNEE) * (t - c * t * t), ys)
        highlight_comp = c * (1.0 - _HL_KNEE)

    ys = np.clip(ys, 0.0, 1.0)

    # --- Contrast: gentle S-curve from midtone spread, pivot at (mapped) p50 --------
    spread = p75 - p25
    contrast = 0.0
    if spread < 0.30:
        contrast = 0.35 * min(1.0, (0.30 - spread) / 0.30) * strength
    elif spread > 0.55:
        contrast = -0.25 * min(1.0, (spread - 0.55) / 0.45) * strength
    if abs(contrast) > 1e-4:
        a = max(1.0 + contrast, 0.3)
        pivot = float(np.clip(np.interp(p50, xs, ys), 0.05, 0.95))
        lo = ys <= pivot
        ys = np.where(
            lo,
            pivot * (ys / pivot) ** a,
            1.0 - (1.0 - pivot) * ((1.0 - ys) / (1.0 - pivot)) ** a,
        )

    # --- ONE composed monotone curve: PCHIP over control points ---------------------
    cy = np.interp(_CONTROL_X, xs, ys)
    cy = np.maximum.accumulate(np.clip(cy, 0.0, 1.0))  # enforce monotone control data
    curve = PchipInterpolator(_CONTROL_X, cy)
    lut_x = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    lut_y = np.clip(curve(lut_x), 0.0, 1.0)

    log = {
        "exposure_ev": round(ev, 4),
        "shadow_lift": round(float(shadow_lift), 4),
        "highlight_comp": round(float(highlight_comp), 4),
        "contrast": round(float(contrast), 4),
    }
    return lut_x, lut_y, log


def _vibrance(bgr: np.ndarray, strength: float) -> tuple[np.ndarray, float]:
    """Saturation boost weighted toward low-sat pixels; skin hues get <= 1/3 of it.

    `bgr` is float32 in [0, 1]; returns (new float32 BGR in [0, 1], max boost applied).
    """
    max_boost = _MAX_VIBRANCE * strength
    if max_boost <= 0.0:
        return bgr, 0.0
    # float32 BGR in [0,1] -> HSV: H in [0,360], S and V in [0,1]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]

    # Skin detection on uint8 YCrCb: Y/Cr/Cb all in [0,255], Cr/Cb offset by 128.
    u8 = np.clip(np.round(bgr * 255.0), 0, 255).astype(np.uint8)
    ycrcb = cv2.cvtColor(u8, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin = (
        (cr >= _SKIN_CR[0]) & (cr <= _SKIN_CR[1])
        & (cb >= _SKIN_CB[0]) & (cb <= _SKIN_CB[1])
    )

    boost = max_boost * (1.0 - s)
    boost = np.where(skin, boost * (1.0 / 3.0), boost).astype(np.float32)
    hsv[:, :, 1] = np.clip(s * (1.0 + boost), 0.0, 1.0)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return np.clip(out, 0.0, 1.0), max_boost


def auto_tone(
    img: np.ndarray, stats: "ImageStats", strength: float = 1.0
) -> tuple[np.ndarray, dict]:
    """Auto exposure / shadows / highlights / contrast / local contrast / vibrance.

    Args:
        img: BGR uint8 image (not mutated).
        stats: precomputed ImageStats of `img`.
        strength: linear scale of every adjustment; 0 disables.

    Returns:
        (new BGR uint8 image, edit log dict).
    """
    strength = max(0.0, float(strength))
    if strength == 0.0:
        log = {
            "exposure_ev": 0.0,
            "shadow_lift": 0.0,
            "highlight_comp": 0.0,
            "contrast": 0.0,
            "vibrance": 0.0,
        }
        return img.copy(), log

    f = img.astype(np.float32) / 255.0
    # float32 BGR in [0,1] -> Lab: L in [0,100], a/b in [-127,127]
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
    luma = lab[:, :, 0] * (1.0 / 100.0)  # L normalized to [0,1]

    # The curve is applied to L*, so its control statistics must live in the same
    # domain. stats.luma_p is Rec.601 luma; L* is perceptually expanded in the
    # shadows (Y=0.2 -> L*~0.52), so luma-domain percentiles overshoot exposure
    # on dark images. Recompute the curve stats from L* (strided sample is ample).
    ls = luma[::4, ::4]
    pcts = {p: float(np.percentile(ls, p)) for p in (1, 5, 25, 50, 75, 95, 99)}
    curve_stats = replace(
        stats, luma_p=pcts, clipped_high=float(np.mean(ls > 0.992))
    )  # 0.992 = L*/100 at Y=0.98

    lut_x, lut_y, curve_log = _build_curve(curve_stats, strength)
    luma2 = np.interp(luma, lut_x, lut_y).astype(np.float32)

    # Local contrast: CLAHE needs uint8 input; convert L, apply, convert back,
    # blend at 25% x strength.
    l_u8 = np.clip(np.round(luma2 * 255.0), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=_CLAHE_CLIP, tileGridSize=_CLAHE_TILE)
    l_clahe = clahe.apply(l_u8).astype(np.float32) / 255.0
    w = min(_CLAHE_BLEND * strength, 1.0)
    luma3 = np.clip((1.0 - w) * luma2 + w * l_clahe, 0.0, 1.0)

    lab[:, :, 0] = luma3 * 100.0  # back to Lab's L range [0,100]
    # Lab (L 0..100, a/b -127..127) -> float32 BGR ~[0,1]
    bgr = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)

    bgr, vib = _vibrance(bgr, strength)
    out = np.clip(np.round(bgr * 255.0), 0, 255).astype(np.uint8)

    log = dict(curve_log)
    log["vibrance"] = round(float(vib), 4)
    logger.debug("auto_tone: %s", log)
    return out, log
