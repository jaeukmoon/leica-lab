"""Model weight fetching: download to models/ if missing, with size check.

Called lazily from engine/denoise.py and engine/face.py — the server must
start even offline, so a failed download raises and the caller degrades
gracefully to its classical fallback.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

logger = logging.getLogger("leica")

MODELS_DIR = Path(__file__).resolve().parent

WEIGHTS: dict[str, str] = {
    "scunet_color_real_psnr.pth": "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
}

# Minimum plausible size per weight file (guards against saving an HTML error
# page as weights). The genuine YuNet ONNX is only ~232 KB, so a blanket
# 1 MB floor would reject the real file — SCUNet keeps the 1 MB floor.
_MIN_BYTES: dict[str, int] = {
    "scunet_color_real_psnr.pth": 1_000_000,
    "face_detection_yunet_2023mar.onnx": 100_000,
}

_RETRIES = 3
_TIMEOUT_S = 60


def ensure_weights(name: str) -> Path:
    """Return the local path of weight file ``name``, downloading if missing.

    Raises ``KeyError`` for an unknown name and ``RuntimeError`` when the
    download cannot be completed (offline, server error, truncated file).
    """
    if name not in WEIGHTS:
        raise KeyError(f"unknown weight name: {name!r}")
    dest = MODELS_DIR / name
    min_bytes = _MIN_BYTES.get(name, 1_000_000)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    url = WEIGHTS[name]
    import requests  # lazy: importing this module must work without network deps

    last_err: Exception | None = None
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, _RETRIES + 1):
        try:
            logger.info("downloading %s (attempt %d/%d) from %s", name, attempt, _RETRIES, url)
            with requests.get(url, stream=True, timeout=_TIMEOUT_S, allow_redirects=True) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
            size = tmp.stat().st_size
            if size < min_bytes:
                raise RuntimeError(f"downloaded file too small: {size} bytes < {min_bytes}")
            tmp.replace(dest)
            logger.info("saved %s (%d bytes)", dest, size)
            return dest
        except Exception as exc:
            last_err = exc
            logger.warning("download of %s failed (attempt %d/%d): %s", name, attempt, _RETRIES, exc)
            tmp.unlink(missing_ok=True)
            if attempt < _RETRIES:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"could not download {name} after {_RETRIES} attempts: {last_err}")
