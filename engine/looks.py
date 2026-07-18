"""Built-in creative looks: film stocks + famous-photographer styles.

Each look is a FIXED parametric recipe — tone curve on L of Lab (PCHIP over
hand-tuned control points), split-tone Lab a/b casts (shadows/mids/highlights
tents on L), global + per-hue-band saturation with the skin-hue protection box
from adjust.py, optional B&W channel mix, and grain/vignette through the
manual-adjust finishing stage. Unlike user presets (adaptive statistics
transfer in engine/preset.py), a look renders the same recipe on every image;
`strength` crossfades the result with the input.

Wire-up: the UI lists looks in the preset dropdown (`builtin: true` entries
from /api/presets) and /api/preset/apply routes `look_<key>` ids here, so
looks inherit the preset semantics (batch, strength slider, chaining on the
enhanced output, manual-adjust reset).
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from engine.adjust import AdjustParams, _apply_finishing, _skin_mask

logger = logging.getLogger("leica")

_SKIN_SOFTEN = 1.0 / 3.0   # skin-hue pixels get 1/3 of any saturation change

# Hue-band centers for per-band saturation (float32 HSV: H in [0, 360]).
_HUE_ORDER = ("red", "orange", "yellow", "green", "cyan", "blue", "magenta")
_HUE_CENTERS = (0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 300.0)

# Look spec keys (all optional except name/curve):
#   name      display name (Korean UI label)
#   curve     [(x, y), ...] monotone control points on L in [0, 1]
#   bw        (wr, wg, wb) channel mix -> grayscale (weights normalized)
#   cast      {"shadows"|"mids"|"highlights": (da, db)} Lab a/b offsets
#   sat       global saturation multiplier
#   hue_sat   {band: multiplier} per hue band (missing bands = 1.0)
#   grain     0..100  (manual-adjust grain units)
#   vignette  -100..100
LOOKS: dict[str, dict[str, Any]] = {
    # ---------------------------------------------------------------- films
    "portra400": {
        "name": "필름 · 포트라 400",
        "curve": [(0.0, 0.03), (0.25, 0.26), (0.5, 0.52), (0.75, 0.78), (1.0, 0.97)],
        "cast": {"shadows": (-1.0, -2.0), "mids": (2.0, 4.0), "highlights": (1.0, 5.0)},
        "sat": 0.94,
        "hue_sat": {"green": 0.80, "cyan": 0.85, "blue": 0.90, "orange": 1.02},
        "grain": 10.0,
    },
    "kodakgold200": {
        "name": "필름 · 코닥 골드 200",
        "curve": [(0.0, 0.02), (0.25, 0.24), (0.5, 0.53), (1.0, 0.99)],
        "cast": {"shadows": (0.0, -1.0), "mids": (3.0, 8.0), "highlights": (2.0, 6.0)},
        "sat": 1.06,
        "hue_sat": {"green": 0.90, "blue": 0.95, "red": 1.05},
        "grain": 8.0,
    },
    "fuji400h": {
        "name": "필름 · 후지 Pro 400H",
        "curve": [(0.0, 0.05), (0.3, 0.33), (0.7, 0.72), (1.0, 0.95)],
        "cast": {"shadows": (-3.0, -3.0), "mids": (-2.0, 1.0), "highlights": (0.0, 2.0)},
        "sat": 0.85,
        "hue_sat": {"green": 1.02, "blue": 0.90, "red": 0.95},
        "grain": 6.0,
    },
    "cinestill800t": {
        "name": "필름 · 시네스틸 800T",
        "curve": [(0.0, 0.05), (0.5, 0.50), (1.0, 0.96)],
        "cast": {"shadows": (-5.0, -10.0), "highlights": (4.0, 10.0)},
        "sat": 0.95,
        "hue_sat": {"cyan": 1.05},
        "grain": 14.0,
        "vignette": -10.0,
    },
    "trix400": {
        "name": "필름 · 트라이-X 400 (B&W)",
        "bw": (0.30, 0.59, 0.11),
        "curve": [(0.0, 0.02), (0.3, 0.24), (0.7, 0.76), (1.0, 0.99)],
        "grain": 24.0,
        "vignette": -8.0,
    },
    # --------------------------------------------------------- photographers
    "cartierbresson": {
        "name": "작가 · 카르티에-브레송 (B&W)",
        "bw": (0.30, 0.59, 0.11),
        "curve": [(0.0, 0.03), (0.25, 0.24), (0.75, 0.77), (1.0, 0.97)],
        "grain": 12.0,
        "vignette": -10.0,
    },
    "anseladams": {
        # Red-filter channel mix: skies/blues go dark, the zone-system drama.
        "name": "작가 · 안셀 아담스 (B&W)",
        "bw": (0.55, 0.35, 0.10),
        "curve": [(0.0, 0.0), (0.25, 0.18), (0.5, 0.50), (0.75, 0.82), (1.0, 1.0)],
        "grain": 4.0,
        "vignette": -6.0,
    },
    "moriyama": {
        "name": "작가 · 모리야마 다이도 (B&W)",
        "bw": (0.34, 0.55, 0.11),
        "curve": [(0.0, 0.0), (0.35, 0.20), (0.65, 0.80), (1.0, 1.0)],
        "grain": 35.0,
        "vignette": -22.0,
    },
    "saulleiter": {
        "name": "작가 · 솔 라이터",
        "curve": [(0.0, 0.08), (0.35, 0.36), (0.65, 0.66), (1.0, 0.92)],
        "cast": {"shadows": (0.0, -2.0), "mids": (2.0, 6.0), "highlights": (1.0, 4.0)},
        "sat": 0.78,
        "hue_sat": {"red": 1.15, "orange": 1.05, "green": 0.70, "cyan": 0.70, "blue": 0.85},
        "grain": 10.0,
        "vignette": -14.0,
    },
    "eggleston": {
        "name": "작가 · 윌리엄 이글스턴",
        "curve": [(0.0, 0.0), (0.25, 0.21), (0.5, 0.52), (0.75, 0.78), (1.0, 0.99)],
        "cast": {"mids": (1.0, 3.0)},
        "sat": 1.12,
        "hue_sat": {"red": 1.12, "blue": 1.05},
        "grain": 6.0,
    },
}


def list_looks() -> list[dict[str, Any]]:
    """Preset-list entries for the built-in looks (id prefix `look_`)."""
    return [
        {"id": f"look_{key}", "name": spec["name"], "created": "",
         "thumb": None, "builtin": True}
        for key, spec in LOOKS.items()
    ]


def is_look_id(preset_id: str) -> bool:
    return preset_id.startswith("look_") and preset_id[5:] in LOOKS


def _hue_sat_factor(hue_deg: np.ndarray, hue_sat: dict[str, float]) -> np.ndarray:
    """Per-pixel saturation multiplier, smoothly interpolated around the hue
    circle through the 7 band centers (missing bands = 1.0)."""
    fp = [float(hue_sat.get(band, 1.0)) for band in _HUE_ORDER]
    xp = list(_HUE_CENTERS) + [360.0]
    fp = fp + [fp[0]]  # wrap red
    return np.interp(hue_deg, xp, fp).astype(np.float32)


def apply_look(img: np.ndarray, look_id: str, strength: float = 1.0
               ) -> tuple[np.ndarray, dict]:
    """Render one built-in look on a BGR uint8 image.

    Args:
        img: BGR uint8 image (not mutated).
        look_id: `look_<key>` or bare `<key>` from LOOKS.
        strength: 0..1 crossfade between the input and the full recipe.

    Returns:
        (new BGR uint8 image, edit log dict).
    """
    key = look_id[5:] if look_id.startswith("look_") else look_id
    spec = LOOKS.get(key)
    if spec is None:
        raise KeyError(f"unknown look: {look_id}")
    s = float(np.clip(strength, 0.0, 1.0))
    src = img.astype(np.float32) / 255.0
    log = {"look": key, "look_name": spec["name"], "strength": round(s, 3)}
    if s <= 1e-6:
        return img.copy(), log

    out = src
    bw = spec.get("bw")
    if bw:
        wr, wg, wb = (float(v) for v in bw)
        total = wr + wg + wb
        luma = (out[..., 2] * wr + out[..., 1] * wg + out[..., 0] * wb) / total
        out = np.repeat(luma[..., None], 3, axis=2)

    # Tone curve on L of Lab (monotone PCHIP over the recipe control points).
    lab = cv2.cvtColor(np.clip(out, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    xs = np.array([p[0] for p in spec["curve"]], dtype=np.float64)
    ys = np.maximum.accumulate(np.clip([p[1] for p in spec["curve"]], 0.0, 1.0))
    curve = PchipInterpolator(xs, ys)
    luma01 = np.clip(lab[:, :, 0] * (1.0 / 100.0), 0.0, 1.0)
    luma01 = np.clip(curve(luma01), 0.0, 1.0).astype(np.float32)
    lab[:, :, 0] = luma01 * 100.0

    # Split-tone casts: shadows/mids/highlights tents on the curved L.
    cast = spec.get("cast")
    if cast and not bw:
        w_sh = np.clip((0.5 - luma01) / 0.5, 0.0, 1.0)
        w_hl = np.clip((luma01 - 0.5) / 0.5, 0.0, 1.0)
        w_mid = 1.0 - w_sh - w_hl
        sh = cast.get("shadows", (0.0, 0.0))
        mid = cast.get("mids", (0.0, 0.0))
        hl = cast.get("highlights", (0.0, 0.0))
        lab[:, :, 1] += sh[0] * w_sh + mid[0] * w_mid + hl[0] * w_hl
        lab[:, :, 2] += sh[1] * w_sh + mid[1] * w_mid + hl[1] * w_hl
    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)

    # Saturation: global x per-hue-band, skin-hue softened (1/3 of the change).
    if not bw and (abs(spec.get("sat", 1.0) - 1.0) > 1e-6 or spec.get("hue_sat")):
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        factor = np.full(hsv.shape[:2], float(spec.get("sat", 1.0)), dtype=np.float32)
        if spec.get("hue_sat"):
            factor = factor * _hue_sat_factor(hsv[:, :, 0], spec["hue_sat"])
        skin = _skin_mask(out)
        factor = np.where(skin, 1.0 + (factor - 1.0) * _SKIN_SOFTEN, factor)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0.0, 1.0)
        out = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 0.0, 1.0)

    # Grain / vignette through the shared finishing stage (fixed grain seed).
    fin = AdjustParams(grain=float(spec.get("grain", 0.0)),
                       vignette=float(spec.get("vignette", 0.0)))
    out, _fin_log = _apply_finishing(out, fin)

    if s < 1.0 - 1e-6:
        out = src * (1.0 - s) + out * s
    u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    logger.debug("apply_look: %s", log)
    return u8, log
