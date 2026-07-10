"""Preset (tone transfer) engine.

A preset stores TARGET STATISTICS (not a fixed LUT): luma percentile targets,
midtone Lab a/b moments and per-hue-bin saturation means. Each image is
adaptively matched to those statistics, which keeps a batch consistent.

Color-space convention for this module: all cv2 color conversions run on
float32 BGR input in [0, 1]. In that regime cv2 returns
  - LAB: L in [0, 100], a/b in [-127, 127]
  - HSV: H in [0, 360), S/V in [0, 1]
The only uint8 conversion is the YCrCb skin mask (Cr/Cb offset by 128).
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

logger = logging.getLogger("leica")

PRESET_VERSION: int = 1

_PERCENTILES: list[int] = [1, 5, 25, 50, 75, 95, 99]
_HUE_BINS: int = 12
_SAT_MIN: float = 0.05  # pixels below this saturation carry no reliable hue
_MIDTONE_LO: float = 0.15
_MIDTONE_HI: float = 0.85
_AB_SHIFT_CAP: float = 8.0  # cap |mean shift| in Lab a/b units
_AB_STD_RATIO_LO: float = 0.6
_AB_STD_RATIO_HI: float = 1.5
_SAT_RATIO_LO: float = 0.5
_SAT_RATIO_HI: float = 1.6
_COUNT_W_FULL: float = 0.02  # hue bin covering >= 2% of ref pixels gets full weight
_FIT_MAX_SIDE: int = 1024  # refs are downscaled for statistics (robust + fast)
_THUMB_MAX_SIDE: int = 160
_X_EPS: float = 1e-4  # epsilon for strictly-increasing curve control points
_MAX_STRETCH: float = 3.0  # max p1..p99 luma expansion when matching a preset


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _to_float(img: np.ndarray) -> np.ndarray:
    """uint8 BGR -> float32 BGR in [0, 1]."""
    return img.astype(np.float32) / 255.0


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """float32 BGR in [0, 1] -> uint8 BGR (clip + round)."""
    return np.clip(img * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _downscale(img: np.ndarray, max_side: int) -> np.ndarray:
    """Return img resized so max(h, w) <= max_side (unchanged if already small)."""
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _hue_sat_stats(hsv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-hue-bin mean saturation and pixel-count fraction.

    hsv: float32 HSV from a [0,1] BGR image (H in [0,360), S in [0,1]).
    Only pixels with S > _SAT_MIN are binned (near-gray hue is noise).
    Returns (sat_mean[_HUE_BINS], count_frac[_HUE_BINS]) as float64 arrays;
    count_frac is relative to ALL pixels of the image.
    """
    h = hsv[..., 0].ravel()
    s = hsv[..., 1].ravel()
    total = float(h.size)
    sat_mean = np.zeros(_HUE_BINS, dtype=np.float64)
    count = np.zeros(_HUE_BINS, dtype=np.float64)
    sel = s > _SAT_MIN
    if bool(sel.any()):
        bin_idx = np.clip((h[sel] / (360.0 / _HUE_BINS)).astype(np.int64), 0, _HUE_BINS - 1)
        count = np.bincount(bin_idx, minlength=_HUE_BINS).astype(np.float64)
        sat_sum = np.bincount(bin_idx, weights=s[sel].astype(np.float64), minlength=_HUE_BINS)
        nz = count > 0
        sat_mean[nz] = sat_sum[nz] / count[nz]
    return sat_mean, count / total


def _skin_mask(img: np.ndarray) -> np.ndarray:
    """Binary skin-hue likelihood mask (float32 HxW, 0 or 1) from uint8 BGR.

    uint8 YCrCb: Y/Cr/Cb all in 0..255, Cr/Cb offset by 128.
    Skin range per DESIGN.md: Cr in [135, 175], Cb in [80, 125].
    """
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    cr = ycc[..., 1]
    cb = ycc[..., 2]
    mask = (cr >= 135) & (cr <= 175) & (cb >= 80) & (cb <= 125)
    return mask.astype(np.float32)


def _fit_luma_curve(src_v: np.ndarray, dst_v: np.ndarray) -> PchipInterpolator:
    """Monotone PCHIP mapping image luma percentiles -> preset luma targets.

    Prepends (0, 0) and appends (1, 1) anchors, enforces strictly increasing x
    via np.maximum.accumulate + epsilon dedup, and monotone non-decreasing y.
    """
    x = np.concatenate(([0.0], np.asarray(src_v, dtype=np.float64), [1.0]))
    y = np.concatenate(([0.0], np.clip(np.asarray(dst_v, dtype=np.float64), 0.0, 1.0), [1.0]))
    x = np.maximum.accumulate(np.clip(x, 0.0, 1.0))
    y = np.maximum.accumulate(y)
    # Collapse duplicate-x control points to one point with the max y. Pushing
    # duplicates upward by epsilon would shove top points past the (1,1) anchor,
    # capping blown highlights (sky, snow) at a mid target -> gray whites.
    keep_x: list[float] = [float(x[0])]
    keep_y: list[float] = [float(y[0])]
    for xi, yi in zip(x[1:], y[1:]):
        if float(xi) - keep_x[-1] < _X_EPS:
            keep_y[-1] = max(keep_y[-1], float(yi))
        else:
            keep_x.append(float(xi))
            keep_y.append(float(yi))
    if len(keep_x) < 2:  # degenerate (fully flat) -> identity
        keep_x, keep_y = [0.0, 1.0], [0.0, 1.0]
    return PchipInterpolator(keep_x, keep_y)


def _midtone_ab(lab: np.ndarray) -> tuple[float, float, float, float]:
    """Midtone (0.15 < L01 < 0.85) a/b mean and std from float32 Lab
    (L in [0,100], a/b in [-127,127]). Falls back to the full image if the
    midtone mask is empty."""
    l01 = lab[..., 0] / 100.0
    mid = (l01 > _MIDTONE_LO) & (l01 < _MIDTONE_HI)
    if not bool(mid.any()):
        mid = np.ones(l01.shape, dtype=bool)
    a = lab[..., 1][mid]
    b = lab[..., 2][mid]
    return float(a.mean()), float(a.std()), float(b.mean()), float(b.std())


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def fit_preset(ref_images: list[np.ndarray], name: str) -> dict:
    """Fit a preset (target statistics) from reference BGR uint8 images.

    Returns a JSON-serializable dict following the schema v1 in DESIGN.md.
    """
    if not ref_images:
        raise ValueError("fit_preset requires at least one reference image")

    luma_vs: list[np.ndarray] = []
    a_means: list[float] = []
    a_stds: list[float] = []
    b_means: list[float] = []
    b_stds: list[float] = []
    sat_weighted_sum = np.zeros(_HUE_BINS, dtype=np.float64)
    count_frac_sum = np.zeros(_HUE_BINS, dtype=np.float64)

    for ref in ref_images:
        bgr01 = _to_float(_downscale(ref, _FIT_MAX_SIDE))
        # float32 conversion: L in [0,100], a/b in [-127,127]
        lab = cv2.cvtColor(bgr01, cv2.COLOR_BGR2LAB)
        l01 = np.clip(lab[..., 0] / 100.0, 0.0, 1.0)
        luma_vs.append(np.percentile(l01, _PERCENTILES))

        a_m, a_s, b_m, b_s = _midtone_ab(lab)
        a_means.append(a_m)
        a_stds.append(a_s)
        b_means.append(b_m)
        b_stds.append(b_s)

        # float32 conversion: H in [0,360), S/V in [0,1]
        hsv = cv2.cvtColor(bgr01, cv2.COLOR_BGR2HSV)
        sat_mean, count_frac = _hue_sat_stats(hsv)
        sat_weighted_sum += sat_mean * count_frac  # count-weighted merge across refs
        count_frac_sum += count_frac

    v = np.clip(np.mean(np.stack(luma_vs, axis=0), axis=0), 0.0, 1.0)

    sat_mean_merged = np.zeros(_HUE_BINS, dtype=np.float64)
    nz = count_frac_sum > 0
    sat_mean_merged[nz] = sat_weighted_sum[nz] / count_frac_sum[nz]
    count_w = count_frac_sum / float(len(ref_images))

    preset: dict = {
        "id": uuid.uuid4().hex,
        "name": str(name),
        "version": PRESET_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "luma_curve": {
            "p": list(_PERCENTILES),
            "v": [float(x) for x in v],
        },
        "lab_ab": {
            "a_mean": float(np.mean(a_means)),
            "a_std": float(np.mean(a_stds)),
            "b_mean": float(np.mean(b_means)),
            "b_std": float(np.mean(b_stds)),
        },
        "hue_sat": {
            "bins": _HUE_BINS,
            "sat_mean": [float(x) for x in sat_mean_merged],
            "count_w": [float(x) for x in count_w],
        },
        "grain": 0.0,
    }
    logger.info("fit_preset '%s' from %d ref(s): id=%s", name, len(ref_images), preset["id"])
    return preset


def apply_preset(img: np.ndarray, preset: dict, strength: float = 1.0) -> np.ndarray:
    """Apply a fitted preset to a BGR uint8 image. Pure: returns a new array.

    All adjustments are blended with identity by `strength`; pixels in the
    skin-hue range receive at most 50% of the chroma adjustments.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return img.copy()

    bgr01 = _to_float(img)
    # float32 conversion: L in [0,100], a/b in [-127,127]
    lab = cv2.cvtColor(bgr01, cv2.COLOR_BGR2LAB)
    l01 = np.clip(lab[..., 0] / 100.0, 0.0, 1.0)

    # --- 1. luma: PCHIP map image percentiles -> preset targets, blend with identity
    src_v = np.percentile(l01, list(preset["luma_curve"]["p"]))
    tgt_v = np.asarray(preset["luma_curve"]["v"], dtype=np.float64)
    # Stretch guard: a low-contrast image (fog, haze, flat wall) matched to a
    # contrasty preset would be expanded near histogram-equalization levels ->
    # severe banding on 8-bit sources. Damp so the p1..p99 expansion stays <= 3x.
    src_spread = max(float(src_v[-1] - src_v[0]), 1e-3)
    tgt_spread = float(tgt_v[-1] - tgt_v[0])
    stretch = tgt_spread / src_spread
    s_luma = s if stretch <= _MAX_STRETCH else s * (_MAX_STRETCH / stretch)
    curve = _fit_luma_curve(src_v, tgt_v)
    lut_x = np.linspace(0.0, 1.0, 1025)
    lut_y = np.clip(curve(lut_x), 0.0, 1.0)
    mapped = np.interp(l01, lut_x, lut_y).astype(np.float32)
    l_new = (1.0 - s_luma) * l01 + s_luma * mapped  # monotone: blend of two monotone maps

    # per-pixel chroma strength: skin gets <= 50% of the chroma adjustments
    skin = _skin_mask(img)
    s_px = (s * (1.0 - 0.5 * skin)).astype(np.float32)

    # --- 2. color cast: shift midtone a/b means (cap 8 Lab units), scale a/b std
    a = lab[..., 1]
    b = lab[..., 2]
    ia_m, ia_s, ib_m, ib_s = _midtone_ab(lab)
    ia_s = max(ia_s, 1e-6)
    ib_s = max(ib_s, 1e-6)
    p_ab = preset["lab_ab"]
    da = float(np.clip(float(p_ab["a_mean"]) - ia_m, -_AB_SHIFT_CAP, _AB_SHIFT_CAP))
    db = float(np.clip(float(p_ab["b_mean"]) - ib_m, -_AB_SHIFT_CAP, _AB_SHIFT_CAP))
    ra = float(np.clip(float(p_ab["a_std"]) / ia_s, _AB_STD_RATIO_LO, _AB_STD_RATIO_HI))
    rb = float(np.clip(float(p_ab["b_std"]) / ib_s, _AB_STD_RATIO_LO, _AB_STD_RATIO_HI))
    a_new = a + (da + (a - ia_m) * (ra - 1.0)) * s_px
    b_new = b + (db + (b - ib_m) * (rb - 1.0)) * s_px

    lab_out = np.stack(
        [
            np.clip(l_new * 100.0, 0.0, 100.0),
            np.clip(a_new, -127.0, 127.0),
            np.clip(b_new, -127.0, 127.0),
        ],
        axis=-1,
    ).astype(np.float32)
    bgr = np.clip(cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR), 0.0, 1.0)

    # --- 3. per-hue saturation: pull each hue bin toward preset bin mean
    # float32 conversion: H in [0,360), S/V in [0,1]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    img_sat, _ = _hue_sat_stats(hsv)
    hs = preset["hue_sat"]
    p_sat = np.asarray(hs["sat_mean"], dtype=np.float64)
    count_w = np.asarray(hs["count_w"], dtype=np.float64)
    w = np.clip(count_w / _COUNT_W_FULL, 0.0, 1.0)  # hues absent from refs barely touched
    ratio = np.ones(_HUE_BINS, dtype=np.float64)
    have = (img_sat > 1e-4) & (p_sat > 0.0)
    ratio[have] = np.clip(p_sat[have] / img_sat[have], _SAT_RATIO_LO, _SAT_RATIO_HI)
    m_bins = 1.0 + (ratio - 1.0) * w
    # smooth (circular linear) interpolation across bin edges
    bin_w = 360.0 / _HUE_BINS
    centers = (np.arange(_HUE_BINS, dtype=np.float64) + 0.5) * bin_w
    xs = np.concatenate(([centers[0] - bin_w], centers, [centers[-1] + bin_w]))
    ms = np.concatenate(([m_bins[-1]], m_bins, [m_bins[0]]))
    m_px = np.interp(hsv[..., 0], xs, ms).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + (m_px - 1.0) * s_px), 0.0, 1.0)

    out = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 0.0, 1.0)
    return _to_uint8(out)


def save_preset(preset: dict, presets_dir: Path, thumb: np.ndarray | None = None) -> str:
    """Write <id>.json (and <id>_thumb.jpg if a thumb image is given).

    thumb: optional BGR uint8 preview image (e.g. the first reference),
    resized to max side 160 before saving. Returns the preset id.
    """
    presets_dir = Path(presets_dir)
    presets_dir.mkdir(parents=True, exist_ok=True)
    pid = str(preset["id"])
    path = presets_dir / f"{pid}.json"
    path.write_text(json.dumps(preset, ensure_ascii=False, indent=2), encoding="utf-8")
    if thumb is not None:
        thumb_small = _downscale(thumb, _THUMB_MAX_SIDE)
        thumb_path = presets_dir / f"{pid}_thumb.jpg"
        ok = cv2.imwrite(str(thumb_path), thumb_small, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            logger.warning("failed to write preset thumb: %s", thumb_path)
    logger.info("saved preset %s -> %s", pid, path)
    return pid


def load_presets(presets_dir: Path) -> list[dict]:
    """Load all preset dicts from <presets_dir>/*.json, newest first.

    Unreadable/invalid files are skipped with a warning.
    """
    presets_dir = Path(presets_dir)
    presets: list[dict] = []
    if not presets_dir.is_dir():
        return presets
    for path in sorted(presets_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("skipping unreadable preset file: %s", path)
            continue
        if not isinstance(data, dict) or "id" not in data:
            logger.warning("skipping invalid preset file: %s", path)
            continue
        presets.append(data)
    presets.sort(key=lambda d: str(d.get("created", "")), reverse=True)
    return presets


def delete_preset(preset_id: str, presets_dir: Path) -> None:
    """Delete <id>.json and its thumb. Missing files are ignored."""
    pid = str(preset_id)
    if not pid or any(c not in "0123456789abcdef" for c in pid.lower()):
        raise ValueError(f"invalid preset id: {preset_id!r}")
    presets_dir = Path(presets_dir)
    (presets_dir / f"{pid}.json").unlink(missing_ok=True)
    (presets_dir / f"{pid}_thumb.jpg").unlink(missing_ok=True)
    logger.info("deleted preset %s", pid)
