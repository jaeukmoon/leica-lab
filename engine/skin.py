"""Skin smoothing (frequency separation) and skin tone unification.

Both functions are pure: they take a BGR uint8 image plus the FaceInfo list
from engine.face and return (new BGR uint8 image, JSON-serializable log).
They no-op (return a copy) when there are no usable faces or strength <= 0.

Color-space convention for this module: Lab conversions run on float32 BGR
input in [0, 1], so cv2.cvtColor returns L in [0, 100] and a/b in [-127, 127]
(the float convention). The inverse LAB2BGR conversion expects the same ranges.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from engine.face import FaceInfo

logger = logging.getLogger("leica")

# guidedFilter eps on the uint8 intensity scale: 12^2 -> (12/255)^2 ~ 0.0022
# normalized, a moderate edge-preserving smoothing for skin.
_GUIDED_EPS: float = 144.0
_BILATERAL_SIGMA_COLOR: float = 30.0
_BILATERAL_SIGMA_SPACE: float = 20.0
_HIGH_ATTENUATION: float = 0.45  # high-frequency band kept at (1 - 0.45*strength)
_TONE_SHIFT: float = 0.30  # a/b shift toward the median skin chroma, x strength
_TONE_STD_COMPRESS: float = 0.20  # a/b std compression, x strength
_AFFECTED_THRESHOLD: float = 0.05  # blend weight above this counts as "affected"


def smooth_skin(
    img: np.ndarray, faces: list[FaceInfo], strength: float = 0.5
) -> tuple[np.ndarray, dict]:
    """Frequency-separation skin smoothing inside each face's skin mask.

    low = guided filter (bilateral fallback), high = img - low; inside the mask
    the high band is attenuated to (1 - 0.45*strength) so pore texture survives
    while tone evens out. Blended by skin_mask * strength.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    usable = [f for f in faces if f.skin_mask is not None]
    if not usable or s <= 0.0:
        return img.copy(), {"applied": False, "pixel_fraction": 0.0, "strength": s}

    h, w = img.shape[:2]
    out = img.astype(np.float32) / 255.0  # float32 [0,1] working copy
    weight_union = np.zeros((h, w), dtype=np.float32)
    method = "guided"
    for face in usable:
        x, y, fw, fh = face.box
        d = _odd(max(3, int(round(fw / 24.0))))
        # pad covers the mask feather (~fw/8) and the filter footprint
        pad = max(16, fw // 4)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + fw + pad), min(h, y + fh + pad)
        roi_u8 = img[y0:y1, x0:x1]
        low_u8, method = _low_band(roi_u8, d)
        roi_f = roi_u8.astype(np.float32) / 255.0
        low_f = low_u8.astype(np.float32) / 255.0
        smoothed = low_f + (roi_f - low_f) * (1.0 - _HIGH_ATTENUATION * s)
        wgt = face.skin_mask[y0:y1, x0:x1] * s  # float32 [0,1]
        out[y0:y1, x0:x1] = (
            out[y0:y1, x0:x1] * (1.0 - wgt[..., None]) + smoothed * wgt[..., None]
        )
        weight_union[y0:y1, x0:x1] = np.maximum(weight_union[y0:y1, x0:x1], wgt)

    frac = float(np.count_nonzero(weight_union > _AFFECTED_THRESHOLD)) / float(h * w)
    out_u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    log = {"applied": True, "pixel_fraction": frac, "strength": s, "method": method}
    logger.debug("smooth_skin: %s", log)
    return out_u8, log


def unify_skin_tone(
    img: np.ndarray, faces: list[FaceInfo], strength: float = 0.5
) -> tuple[np.ndarray, dict]:
    """Reduce blotchiness/redness inside the union skin mask.

    Each masked pixel's a/b (Lab) is shifted 30%*strength toward the robust
    (median) skin a/b, and the a/b spread around that median is compressed by
    20%*strength. L is untouched, so the overall look does not change.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    masks = [f.skin_mask for f in faces if f.skin_mask is not None]
    no_op_log = {"applied": False, "pixel_fraction": 0.0, "strength": s}
    if not masks or s <= 0.0:
        return img.copy(), no_op_log

    union = np.maximum.reduce(masks).astype(np.float32)  # float32 HxW [0,1]
    sel = union > 0.25  # strong-skin pixels for the robust statistics
    if int(np.count_nonzero(sel)) < 50:
        sel = union > _AFFECTED_THRESHOLD
    if int(np.count_nonzero(sel)) < 50:
        return img.copy(), no_op_log

    h, w = img.shape[:2]
    f = img.astype(np.float32) / 255.0
    # float32 [0,1] BGR -> Lab: L in [0,100], a/b in [-127,127] (float convention)
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
    for ch in (1, 2):
        c = lab[:, :, ch]
        med = float(np.median(c[sel]))
        shifted = c + (_TONE_SHIFT * s) * (med - c)  # 30%*strength toward median
        adjusted = med + (shifted - med) * (1.0 - _TONE_STD_COMPRESS * s)  # compress std
        lab[:, :, ch] = c + union * (adjusted - c)
    # Lab (L 0..100, a/b +/-127) -> float32 [0,1] BGR
    out_f = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    out_u8 = np.clip(np.rint(out_f * 255.0), 0, 255).astype(np.uint8)

    frac = float(np.count_nonzero(union > _AFFECTED_THRESHOLD)) / float(h * w)
    log = {"applied": True, "pixel_fraction": frac, "strength": s}
    logger.debug("unify_skin_tone: %s", log)
    return out_u8, log


def _odd(k: int) -> int:
    return k if k % 2 == 1 else k + 1


def _low_band(roi: np.ndarray, d: int) -> tuple[np.ndarray, str]:
    """Low-frequency band of a BGR uint8 ROI: guided filter, bilateral fallback."""
    try:
        low = cv2.ximgproc.guidedFilter(
            guide=roi, src=roi, radius=max(1, d // 2), eps=_GUIDED_EPS
        )
        return low, "guided"
    except AttributeError:  # cv2.ximgproc missing (non-contrib OpenCV build)
        low = cv2.bilateralFilter(
            roi, d, _BILATERAL_SIGMA_COLOR, _BILATERAL_SIGMA_SPACE
        )
        return low, "bilateral"
