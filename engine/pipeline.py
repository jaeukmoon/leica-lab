"""Orchestration for leica-lab: auto_enhance() and apply_preset_to_image().

Pipeline order (per DESIGN.md):
    stats -> denoise(sigma) -> faces -> wb(faces) -> tone -> unify_skin_tone -> smooth_skin

All engine functions are pure (input image is never mutated). Images are BGR
uint8 numpy arrays. This module does no colorspace math itself; it only wires
the engine stages together and merges their edit logs.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np

from engine.analysis import compute_stats
from engine.denoise import denoise
from engine.face import FaceInfo, detect_faces
from engine.preset import apply_preset
from engine.skin import smooth_skin, unify_skin_tone
from engine.tone import auto_tone
from engine.wb import auto_wb

logger = logging.getLogger("leica")


@dataclass
class EnhanceOptions:
    """Per-stage strengths for auto_enhance. A value of 0 disables the stage."""

    tone: float = 1.0
    wb: float = 1.0
    denoise: float = 1.0
    skin_smooth: float = 0.5
    skin_tone: float = 0.5


def _jsonable(value: object) -> object:
    """Recursively coerce numpy scalar types to plain Python scalars.

    The merged edit log must contain only JSON-serializable values; engine
    stage logs may carry numpy float32/bool_ scalars.
    """
    if isinstance(value, dict):
        return {key: _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(val) for val in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def auto_enhance(img: np.ndarray, opts: EnhanceOptions) -> tuple[np.ndarray, dict]:
    """Run the full auto-enhance pipeline on one BGR uint8 image.

    Returns (new image, merged edit log). The log has the shape
    {"stats": {...}, "denoise": {...}, "wb": {...}, "tone": {...}, "skin": {...}};
    disabled stages log {"skipped": True}.
    """
    stats = compute_stats(img)
    log: dict = {"stats": asdict(stats)}
    out = img

    # 1. Denoise (uses the noise sigma estimated on the original image).
    if opts.denoise > 0:
        out, log["denoise"] = denoise(out, stats.noise_sigma, strength=opts.denoise)
    else:
        log["denoise"] = {"skipped": True}

    # 2. Face detection — only needed if a consumer stage (wb / skin) is on.
    #    Degrade gracefully: detection failure (missing dep, missing weights,
    #    offline) must never break the pipeline.
    faces: list[FaceInfo] = []
    if opts.wb > 0 or opts.skin_tone > 0 or opts.skin_smooth > 0:
        try:
            faces = detect_faces(out)
        except Exception:
            logger.warning(
                "face detection failed; continuing without faces", exc_info=True
            )
            faces = []

    # 3. White balance (face-assisted when faces were found).
    if opts.wb > 0:
        boxes = [face.box for face in faces] if faces else None
        out, log["wb"] = auto_wb(out, face_boxes=boxes, strength=opts.wb)
    else:
        log["wb"] = {"skipped": True}

    # 4. Adaptive tone curve (uses the stats computed up front).
    if opts.tone > 0:
        out, log["tone"] = auto_tone(out, stats, strength=opts.tone)
    else:
        log["tone"] = {"skipped": True}

    # 5. Skin: unify tone first, then smooth (both no-op with empty faces).
    skin_log: dict = {}
    if opts.skin_tone > 0:
        out, skin_log["unify"] = unify_skin_tone(out, faces, strength=opts.skin_tone)
    else:
        skin_log["unify"] = {"skipped": True}
    if opts.skin_smooth > 0:
        out, skin_log["smooth"] = smooth_skin(out, faces, strength=opts.skin_smooth)
    else:
        skin_log["smooth"] = {"skipped": True}
    log["skin"] = skin_log

    # Purity guarantee: if every stage was disabled, still return a new array.
    if out is img:
        out = img.copy()

    return out, {key: _jsonable(val) for key, val in log.items()}


def apply_preset_to_image(img: np.ndarray, preset: dict, strength: float) -> np.ndarray:
    """Apply a fitted preset to one BGR uint8 image at the given strength."""
    return apply_preset(img, preset, strength=strength)
