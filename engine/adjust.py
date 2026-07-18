"""Manual color adjustments: the Lightroom-style basic panel.

Thirteen sliders, each in UI units with 0 as a strict no-op:
exposure / contrast / highlights / shadows / whites / blacks (light),
temp / tint / vibrance / saturation (color), and
sharpen / grain / vignette (finishing; sharpen and grain are [0, 100]).

Processing order mirrors the auto pipeline (wb -> tone -> chroma -> finish):
  1. temp/tint WB gains in LINEAR light (like wb.py),
  2. one composed monotone 1D curve on L of Lab (like tone.py: dense-grid
     composition -> control points -> PCHIP). The regional stages run FIRST,
     on the identity ramp, so their regions live on input luminance (another
     slider can never empty them) and each stage is individually monotone
     (|amplitude x max weight slope| < 1); exposure and contrast compose after
     as monotone maps, so the whole curve is monotone by construction,
  3. vibrance/saturation on HSV S with the same skin-hue protection as tone.py,
  4. finishing on L of Lab: unsharp-mask sharpen -> vignette -> film grain.

Geometry (rot90 / straighten angle / normalized crop) is a separate
`GeomParams` + `apply_geometry` pass on the uint8 image; the server runs it
BEFORE `manual_adjust` so the crop rect means the same thing at preview and
full resolution.

Lab/HSV conventions match tone.py: cv2.cvtColor on float32 BGR in [0, 1]
returns L in [0, 100] (normalized to [0, 1] for curve math), HSV S/V in [0, 1].
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, fields

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

# Same linear-light round trip as auto WB; gains must compose identically.
from engine.wb import _linear_to_srgb, _srgb_to_linear

logger = logging.getLogger("leica")

_EV_RANGE = 2.0          # exposure +-100 -> +-2.0 EV (L*-domain gain, as in tone.py)
_CONTRAST_RANGE = 0.6    # contrast +-100 -> power-curve a in [0.4, 1.6]
_CONTRAST_PIVOT = 0.45   # fixed pivot (manual edits must be image-independent)
_HL_MAX = 0.20           # highlights +-100 -> +-0.20 at the weight peak
_SH_MAX = 0.20           # shadows    +-100 -> +-0.20 at the weight peak
_WHT_MAX = 0.15          # whites     +-100 -> +-0.15 at the white point
_BLK_MAX = 0.15          # blacks     +-100 -> +-0.15 at the black point
_TEMP_GAIN = 0.25        # temp +-100 -> R/B linear-light gains 1 -+ 0.25
_TINT_GAIN = 0.20        # tint +-100 -> G linear-light gain 1 -+ 0.20
_VIB_RANGE = 0.5         # vibrance +-100 -> up to +-50% saturation change
_SAT_UP = 0.6            # saturation +100 -> x1.6
_SKIN_PROTECT = 1.0 / 3.0
_SHARP_MAX = 1.2         # sharpen 100 -> +120% of the high-frequency L residual
_SHARP_SIGMA = 1.4       # unsharp gaussian sigma (px)
_GRAIN_MAX = 0.04        # grain 100 -> gaussian sigma 0.04 on L
_VIG_MAX = 0.35          # vignette +-100 -> corner L x (1 +- 0.35)
_ANGLE_MAX = 15.0        # straighten range in degrees

# Skin-hue box in uint8 YCrCb — same box as tone.py's vibrance stage.
_SKIN_CR = (135, 175)
_SKIN_CB = (80, 125)

# Fixed control-point abscissae for the final PCHIP curve (same set as tone.py).
_CONTROL_X = np.array(
    [0.0, 0.03, 0.07, 0.12, 0.20, 0.30, 0.42, 0.55, 0.68, 0.80, 0.90, 0.96, 1.0],
    dtype=np.float64,
)


@dataclass
class AdjustParams:
    """Manual adjustment values in UI units [-100, 100]; 0 disables a control.
    sharpen/grain are one-sided [0, 100]."""

    exposure: float = 0.0
    contrast: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    whites: float = 0.0
    blacks: float = 0.0
    temp: float = 0.0
    tint: float = 0.0
    vibrance: float = 0.0
    saturation: float = 0.0
    sharpen: float = 0.0
    grain: float = 0.0
    vignette: float = 0.0


def params_from_dict(raw: dict) -> AdjustParams:
    """Build AdjustParams from a request dict: unknown keys ignored, values
    coerced to float and clamped to [-100, 100] (bad values become 0)."""
    valid = {f.name for f in fields(AdjustParams)}
    kwargs: dict[str, float] = {}
    for key, value in raw.items():
        if key not in valid:
            continue
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = 0.0
        if not np.isfinite(v):
            v = 0.0
        kwargs[key] = float(np.clip(v, -100.0, 100.0))
    for key in ("sharpen", "grain"):  # one-sided controls
        if key in kwargs:
            kwargs[key] = max(0.0, kwargs[key])
    return AdjustParams(**kwargs)


# ---------------------------------------------------------------------------
# Geometry: rot90 / straighten / crop (applied BEFORE the color pipeline)
# ---------------------------------------------------------------------------

@dataclass
class GeomParams:
    """Geometry: clockwise quarter turns, fine straighten angle in degrees
    (+ = clockwise), and a normalized (x, y, w, h) crop rect on the rotated
    canvas (None = full frame)."""

    rot90: int = 0
    angle: float = 0.0
    crop: tuple[float, float, float, float] | None = None


def geom_from_dict(raw: dict | None) -> GeomParams:
    """Build GeomParams from a request dict: values validated and clamped,
    a full-frame crop collapses to None."""
    if not isinstance(raw, dict):
        return GeomParams()
    try:
        rot90 = int(raw.get("rot90", 0)) % 4
    except (TypeError, ValueError):
        rot90 = 0
    try:
        angle = float(raw.get("angle", 0.0))
    except (TypeError, ValueError):
        angle = 0.0
    if not np.isfinite(angle):
        angle = 0.0
    angle = float(np.clip(angle, -_ANGLE_MAX, _ANGLE_MAX))
    rect: tuple[float, float, float, float] | None = None
    crop = raw.get("crop")
    if isinstance(crop, (list, tuple)) and len(crop) == 4:
        try:
            vals = [float(v) for v in crop]
        except (TypeError, ValueError):
            vals = []
        if len(vals) == 4 and all(np.isfinite(v) for v in vals):
            x = float(np.clip(vals[0], 0.0, 0.98))
            y = float(np.clip(vals[1], 0.0, 0.98))
            w = float(np.clip(vals[2], 0.02, 1.0 - x))
            h = float(np.clip(vals[3], 0.02, 1.0 - y))
            if w < 0.999 or h < 0.999:
                rect = (x, y, w, h)
    return GeomParams(rot90=rot90, angle=angle, crop=rect)


def geom_is_identity(g: GeomParams) -> bool:
    return g.rot90 == 0 and abs(g.angle) <= 1e-3 and g.crop is None


def inscribed_crop(w: int, h: int, angle_deg: float) -> tuple[float, float, float, float]:
    """Largest axis-aligned rectangle (normalized centered x, y, w, h) fully
    inside a w x h image rotated by angle_deg (rotatedRectWithMaxArea)."""
    a = abs(math.radians(angle_deg))
    if w <= 0 or h <= 0 or a < 1e-6:
        return (0.0, 0.0, 1.0, 1.0)
    width_is_longer = w >= h
    side_long, side_short = (w, h) if width_is_longer else (h, w)
    sin_a, cos_a = math.sin(a), math.cos(a)
    if side_short <= 2.0 * sin_a * cos_a * side_long or abs(sin_a - cos_a) < 1e-10:
        half = 0.5 * side_short
        wr, hr = (half / sin_a, half / cos_a) if width_is_longer else (half / cos_a, half / sin_a)
    else:
        cos_2a = cos_a * cos_a - sin_a * sin_a
        wr = (w * cos_a - h * sin_a) / cos_2a
        hr = (h * cos_a - w * sin_a) / cos_2a
    nw = min(1.0, wr / w)
    nh = min(1.0, hr / h)
    return (0.5 - nw / 2.0, 0.5 - nh / 2.0, nw, nh)


def apply_geometry(img: np.ndarray, g: GeomParams) -> np.ndarray:
    """Rotate (quarter turns + fine angle) and crop one BGR uint8 image.

    The crop rect is normalized to the rotated canvas (fine rotation keeps the
    canvas size and replicates edges). With a fine angle and no crop the
    largest inscribed rectangle is used, so replicated border pixels never
    leak into an un-cropped straighten."""
    if geom_is_identity(g):
        return img.copy()
    out = img
    if g.rot90:
        code = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180,
                3: cv2.ROTATE_90_COUNTERCLOCKWISE}[g.rot90]
        out = cv2.rotate(out, code)
    h, w = out.shape[:2]
    if abs(g.angle) > 1e-3:
        # cv2's positive angle is counter-clockwise; the UI's is clockwise.
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -g.angle, 1.0)
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    crop = g.crop
    if crop is None and abs(g.angle) > 1e-3:
        crop = inscribed_crop(w, h, g.angle)
    if crop is not None:
        x0 = int(round(crop[0] * w))
        y0 = int(round(crop[1] * h))
        x1 = min(w, x0 + max(2, int(round(crop[2] * w))))
        y1 = min(h, y0 + max(2, int(round(crop[3] * h))))
        x0 = max(0, min(x0, x1 - 2))
        y0 = max(0, min(y0, y1 - 2))
        out = out[y0:y1, x0:x1]
    return np.ascontiguousarray(out)


def _soft_shoulder(y: np.ndarray, knee: float = 0.90) -> np.ndarray:
    """Smoothly roll off values above `knee` toward 1.0 (same shape as tone.py)."""
    u = np.clip((y - knee) / (1.0 - knee), 0.0, None)
    return np.where(y > knee, knee + (1.0 - knee) * u / (1.0 + u), y)


def _shadow_weight(x: np.ndarray) -> np.ndarray:
    """Unit-peak shadow-region weight: 0 at x=0 (black point held by the
    blacks control instead), peak at 0.25, fading to 0 by x=0.70.

    Max |w'| ~= 4.4, so |_SH_MAX * w'| < 1: the stage y + s*w(y) stays
    strictly monotone over the full slider range (no black crush)."""
    rise = np.clip(x / 0.25, 0.0, 1.0)
    fall = np.clip((0.70 - x) / 0.45, 0.0, 1.0)
    return rise * fall * fall


def _highlight_weight(x: np.ndarray) -> np.ndarray:
    """Unit-peak highlight-region weight: 0 below x=0.30 and at x=1.0 (white
    point held by the whites control instead), peak at 0.75.

    Max |w'| ~= 4.4, so |_HL_MAX * w'| < 1: the stage y + s*w(y) stays
    strictly monotone over the full slider range (no white blowout)."""
    rise = np.clip((x - 0.30) / 0.45, 0.0, 1.0)
    fall = np.clip((1.0 - x) / 0.25, 0.0, 1.0)
    return rise * rise * fall


def _build_curve(p: AdjustParams) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compose shadows/highlights/whites/blacks/exposure/contrast into ONE
    monotone curve (dense grid -> control points -> PCHIP, as in tone.py).

    Regional stages run FIRST, on the identity ramp: their regions live on
    input luminance (exposure can never empty them, so no slider goes dead)
    and each stage y + s*w(y) is individually monotone because
    |amplitude x max weight slope| < 1. Exposure and contrast compose after
    as monotone maps, so the whole curve is monotone by construction; the
    control-point maximum.accumulate below is only a numerical safety net.
    """
    exposure = p.exposure / 100.0
    contrast = p.contrast / 100.0
    highlights = p.highlights / 100.0
    shadows = p.shadows / 100.0
    whites = p.whites / 100.0
    blacks = p.blacks / 100.0

    xs = np.linspace(0.0, 1.0, 513, dtype=np.float64)
    ys = xs.copy()

    # --- Shadows / highlights: bounded regional lifts (peaks 0.25 / 0.75) ------
    if abs(shadows) > 1e-6:
        ys = ys + shadows * _SH_MAX * _shadow_weight(ys)
    if abs(highlights) > 1e-6:
        ys = ys + highlights * _HL_MAX * _highlight_weight(ys)

    # --- Whites / blacks: move the end points (monotone weights, w(end)=1) -----
    if abs(whites) > 1e-6:
        w = np.clip((ys - 0.5) / 0.5, 0.0, 1.0) ** 2
        ys = ys + whites * _WHT_MAX * w
    if abs(blacks) > 1e-6:
        w = np.clip((0.5 - ys) / 0.5, 0.0, 1.0) ** 2
        ys = ys + blacks * _BLK_MAX * w

    # --- Exposure: L*-domain gain with a soft shoulder (never hard-clips) ------
    ev = exposure * _EV_RANGE
    if abs(ev) > 1e-6:
        ys = _soft_shoulder(ys * 2.0 ** ev)

    if np.any(np.diff(ys) < -1e-9):  # stage amplitude bounds make this unreachable
        logger.warning("adjust curve lost monotonicity; params=%s", p)

    ys = np.clip(ys, 0.0, 1.0)

    # --- Contrast: power S-curve around a fixed pivot (image-independent) ------
    if abs(contrast) > 1e-6:
        a = max(1.0 + contrast * _CONTRAST_RANGE, 0.3)
        pivot = _CONTRAST_PIVOT
        lo = ys <= pivot
        ys = np.where(
            lo,
            pivot * (ys / pivot) ** a,
            1.0 - (1.0 - pivot) * ((1.0 - ys) / (1.0 - pivot)) ** a,
        )

    # --- ONE composed monotone curve: PCHIP over control points ----------------
    cy = np.interp(_CONTROL_X, xs, ys)
    cy = np.maximum.accumulate(np.clip(cy, 0.0, 1.0))  # enforce monotone control data
    curve = PchipInterpolator(_CONTROL_X, cy)
    lut_x = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    lut_y = np.clip(curve(lut_x), 0.0, 1.0)

    log = {
        "exposure_ev": round(ev, 4),
        "contrast": round(contrast * _CONTRAST_RANGE, 4),
        "highlights": round(highlights * _HL_MAX, 4),
        "shadows": round(shadows * _SH_MAX, 4),
        "whites": round(whites * _WHT_MAX, 4),
        "blacks": round(blacks * _BLK_MAX, 4),
    }
    return lut_x, lut_y, log


def _curve_is_identity(p: AdjustParams) -> bool:
    return all(
        abs(v) <= 1e-6
        for v in (p.exposure, p.contrast, p.highlights, p.shadows, p.whites, p.blacks)
    )


def _apply_wb_gains(bgr: np.ndarray, p: AdjustParams) -> tuple[np.ndarray, dict[str, float]]:
    """Temp/tint as von Kries gains in linear light (float32 BGR [0,1] in/out).

    temp > 0 warms (R up, B down); tint > 0 shifts magenta (G down)."""
    temp = p.temp / 100.0
    tint = p.tint / 100.0
    gain_r = 1.0 + temp * _TEMP_GAIN
    gain_b = 1.0 - temp * _TEMP_GAIN
    gain_g = 1.0 - tint * _TINT_GAIN
    log = {
        "gain_r": round(gain_r, 4),
        "gain_g": round(gain_g, 4),
        "gain_b": round(gain_b, 4),
    }
    if abs(temp) <= 1e-6 and abs(tint) <= 1e-6:
        return bgr, log
    linear = _srgb_to_linear(bgr)
    linear[:, :, 2] *= gain_r  # R channel (BGR layout)
    linear[:, :, 1] *= gain_g  # G channel
    linear[:, :, 0] *= gain_b  # B channel
    return _linear_to_srgb(linear), log


def _skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of skin-hue pixels (uint8 YCrCb box, as in tone.py)."""
    u8 = np.clip(np.round(bgr * 255.0), 0, 255).astype(np.uint8)
    ycrcb = cv2.cvtColor(u8, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    return (
        (cr >= _SKIN_CR[0]) & (cr <= _SKIN_CR[1])
        & (cb >= _SKIN_CB[0]) & (cb <= _SKIN_CB[1])
    )


def _apply_chroma(bgr: np.ndarray, p: AdjustParams) -> tuple[np.ndarray, dict[str, float]]:
    """Vibrance (sat-weighted, skin-protected) + saturation (uniform) on HSV S.

    Vibrance boosts low-sat pixels first (v > 0) and mutes high-sat pixels
    first (v < 0); skin-hue pixels receive 1/3 of the change in both
    directions. Saturation is a uniform multiplier: -100 reaches full
    grayscale, +100 reaches x1.6.
    """
    vib = p.vibrance / 100.0
    sat = p.saturation / 100.0
    # Log the derived deltas ("derived internal values" contract): saturation's
    # applied factor is 1 + sat for sat < 0 but 1 + sat * _SAT_UP for sat > 0.
    log = {
        "vibrance": round(vib * _VIB_RANGE, 4),
        "saturation": round(sat if sat < 0.0 else sat * _SAT_UP, 4),
    }
    if abs(vib) <= 1e-6 and abs(sat) <= 1e-6:
        return bgr, log
    # float32 BGR in [0,1] -> HSV: H in [0,360], S and V in [0,1]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    if abs(vib) > 1e-6:
        weight = (1.0 - s) if vib > 0.0 else s
        boost = vib * _VIB_RANGE * weight
        skin = _skin_mask(bgr)
        boost = np.where(skin, boost * _SKIN_PROTECT, boost).astype(np.float32)
        s = s * (1.0 + boost)
    if abs(sat) > 1e-6:
        factor = 1.0 + (sat if sat < 0.0 else sat * _SAT_UP)
        s = s * factor
    hsv[:, :, 1] = np.clip(s, 0.0, 1.0)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return np.clip(out, 0.0, 1.0), log


def _apply_finishing(bgr: np.ndarray, p: AdjustParams) -> tuple[np.ndarray, dict[str, float]]:
    """Sharpen (unsharp mask) -> vignette -> film grain, all on L of Lab.

    One Lab round trip; every stage is skipped at 0 so all-zero costs nothing.
    Grain uses a fixed seed so repeated renders of the same params are
    byte-identical (preview/apply/thumb must agree)."""
    sharpen = max(0.0, p.sharpen) / 100.0
    grain = max(0.0, p.grain) / 100.0
    vignette = p.vignette / 100.0
    log = {
        "sharpen": round(sharpen * _SHARP_MAX, 4),
        "grain": round(grain * _GRAIN_MAX, 4),
        "vignette": round(vignette * _VIG_MAX, 4),
    }
    if sharpen <= 1e-6 and grain <= 1e-6 and abs(vignette) <= 1e-6:
        return bgr, log
    lab = cv2.cvtColor(np.clip(bgr, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    luma = lab[:, :, 0] * np.float32(1.0 / 100.0)
    if sharpen > 1e-6:
        blur = cv2.GaussianBlur(luma, (0, 0), _SHARP_SIGMA)
        luma = luma + np.float32(sharpen * _SHARP_MAX) * (luma - blur)
    if abs(vignette) > 1e-6:
        h, w = luma.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rx = (xx - (w - 1) / 2.0) / max(w / 2.0, 1.0)
        ry = (yy - (h - 1) / 2.0) / max(h / 2.0, 1.0)
        r2 = np.clip((rx * rx + ry * ry) / 2.0, 0.0, 1.0)  # 0 center -> 1 corners
        falloff = r2 * r2 * (3.0 - 2.0 * r2)               # smoothstep
        luma = luma * (1.0 + np.float32(vignette * _VIG_MAX) * falloff)
    if grain > 1e-6:
        rng = np.random.default_rng(1913)
        noise = rng.standard_normal(luma.shape, dtype=np.float32)
        luma = luma + np.float32(grain * _GRAIN_MAX) * noise
    lab[:, :, 0] = np.clip(luma, 0.0, 1.0) * 100.0
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return np.clip(out, 0.0, 1.0), log


def solve_wb_from_patch(bgr_patch: np.ndarray) -> tuple[float, float]:
    """Invert the temp/tint gain model for a clicked should-be-neutral patch.

    Args:
        bgr_patch: BGR pixels (uint8 or float32 [0,1]) around the clicked point.

    Returns:
        (temp, tint) UI values in [-100, 100] such that applying them makes the
        patch's mean color neutral in linear light (r*gain_r == g*gain_g ==
        b*gain_b), clipped to the slider range when the cast is too strong.
    """
    f32 = bgr_patch.astype(np.float32)
    if bgr_patch.dtype == np.uint8:
        f32 = f32 / 255.0
    linear = _srgb_to_linear(np.clip(f32.reshape(-1, 1, 3), 0.0, 1.0))
    b, g, r = (float(np.clip(linear[..., i].mean(), 1e-4, 1.0)) for i in range(3))
    # r*(1 + T*_TEMP_GAIN) == b*(1 - T*_TEMP_GAIN)  ->  solve for T
    t = float(np.clip((b - r) / (_TEMP_GAIN * (r + b)), -1.0, 1.0))
    gray = r * (1.0 + t * _TEMP_GAIN)
    # g*(1 - N*_TINT_GAIN) == gray  ->  solve for N
    n = float(np.clip((1.0 - gray / g) / _TINT_GAIN, -1.0, 1.0))
    return round(t * 100.0, 1), round(n * 100.0, 1)


def manual_adjust(img: np.ndarray, params: AdjustParams) -> tuple[np.ndarray, dict]:
    """Apply the manual adjustment set to one BGR uint8 image.

    Args:
        img: BGR uint8 image (not mutated).
        params: slider values in [-100, 100]; all-zero is a strict no-op.

    Returns:
        (new BGR uint8 image, edit log dict of the derived internal values).
    """
    p = AdjustParams(**{
        f.name: float(np.clip(getattr(params, f.name), -100.0, 100.0))
        for f in fields(AdjustParams)
    })

    zero_log = {
        "exposure_ev": 0.0, "contrast": 0.0, "highlights": 0.0, "shadows": 0.0,
        "whites": 0.0, "blacks": 0.0, "gain_r": 1.0, "gain_g": 1.0, "gain_b": 1.0,
        "vibrance": 0.0, "saturation": 0.0,
        "sharpen": 0.0, "grain": 0.0, "vignette": 0.0,
    }
    if all(abs(getattr(p, f.name)) <= 1e-6 for f in fields(AdjustParams)):
        return img.copy(), zero_log

    f32 = img.astype(np.float32) / 255.0

    # 1. White balance (temp/tint) in linear light.
    f32, wb_log = _apply_wb_gains(f32, p)

    # 2. One composed monotone tone curve on L of Lab.
    curve_log = {
        "exposure_ev": 0.0, "contrast": 0.0, "highlights": 0.0,
        "shadows": 0.0, "whites": 0.0, "blacks": 0.0,
    }
    if not _curve_is_identity(p):
        lut_x, lut_y, curve_log = _build_curve(p)
        # float32 BGR in [0,1] -> Lab: L in [0,100], a/b in [-127,127]
        lab = cv2.cvtColor(np.clip(f32, 0.0, 1.0), cv2.COLOR_BGR2LAB)
        luma = lab[:, :, 0] * (1.0 / 100.0)
        lab[:, :, 0] = np.interp(luma, lut_x, lut_y).astype(np.float32) * 100.0
        f32 = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)

    # 3. Vibrance / saturation on HSV S.
    f32, chroma_log = _apply_chroma(np.clip(f32, 0.0, 1.0), p)

    # 4. Finishing: sharpen -> vignette -> grain on L of Lab.
    f32, finish_log = _apply_finishing(f32, p)

    out = np.clip(np.round(f32 * 255.0), 0, 255).astype(np.uint8)
    log = {**curve_log, **wb_log, **chroma_log, **finish_log}
    logger.debug("manual_adjust: %s", log)
    return out, log
