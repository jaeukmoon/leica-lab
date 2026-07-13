"""Image I/O: load/save with EXIF handling, thumbnails, dtype conversion.

Convention: images in memory are BGR uint8 numpy arrays (OpenCV order).
All functions return new arrays and never mutate their input.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

import cv2
import numpy as np
import piexif
from PIL import Image, ImageOps

logger = logging.getLogger("leica")


def load_image(path: str | Path) -> np.ndarray:
    """Load an image file as a BGR uint8 array with EXIF orientation APPLIED.

    PIL handles the orientation transpose; the Orientation tag is later
    stripped on save (see :func:`save_jpeg`) so the pixels are never
    rotated twice.
    """
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    # RGB -> BGR
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _exif_bytes_without_orientation(src_path: str | Path) -> bytes | None:
    """Read EXIF from ``src_path`` and return it serialized with the
    Orientation tag removed. Returns ``None`` if there is no usable EXIF."""
    try:
        exif_dict = piexif.load(str(src_path))
        exif_dict["0th"].pop(piexif.ImageIFD.Orientation, None)
        exif_dict["1st"].pop(piexif.ImageIFD.Orientation, None)
        return piexif.dump(exif_dict)
    except Exception as exc:
        logger.warning("EXIF copy from %s failed, saving without EXIF: %s", src_path, exc)
        return None


def save_jpeg(
    img: np.ndarray,
    path: str | Path,
    src_path: str | Path | None = None,
    quality: int = 95,
) -> None:
    """Save a BGR uint8 array as JPEG.

    If ``src_path`` is given, its EXIF is copied over (via piexif) with the
    Orientation tag stripped, since orientation was already applied at load.

    The write is atomic (unique tmp + replace): outputs can have concurrent
    readers and writers (job worker vs manual-adjust apply), and a partially
    written JPEG must never be visible under the final path.
    """
    # BGR -> RGB for PIL
    rgb = np.ascontiguousarray(img[:, :, ::-1])
    pil = Image.fromarray(rgb, mode="RGB")
    exif_bytes = _exif_bytes_without_orientation(src_path) if src_path is not None else None
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        if exif_bytes is not None:
            pil.save(str(tmp), format="JPEG", quality=quality, exif=exif_bytes)
        else:
            pil.save(str(tmp), format="JPEG", quality=quality)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def make_thumb(img: np.ndarray, max_side: int = 480) -> np.ndarray:
    """Return a copy resized so the longer side is at most ``max_side``."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img.copy()
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def to_float(img: np.ndarray) -> np.ndarray:
    """uint8 BGR -> float32 BGR in [0, 1]."""
    return img.astype(np.float32) / 255.0


def to_uint8(img: np.ndarray) -> np.ndarray:
    """float32 in [0, 1] -> uint8 (clip + round)."""
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
