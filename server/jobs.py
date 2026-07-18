"""In-memory job store + background batch processing for leica-lab.

Batches run on a single-worker ThreadPoolExecutor so GPU work is serialized.
Engine modules are imported lazily inside the worker functions so the server
starts even when a heavy dependency (torch, mediapipe) is broken.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger("leica")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
THUMBS_DIR = DATA_DIR / "thumbs"
ADJUST_DIR = DATA_DIR / "adjust"
PRESETS_DIR = ROOT_DIR / "presets"
WEB_DIR = ROOT_DIR / "web"

# Single worker: serializes GPU access across jobs and across images.
_EXECUTOR = ThreadPoolExecutor(max_workers=1)

# Guards the manual-adjust state files (data/adjust/*) and output writes against
# each other: a finishing job (write_output + clear_adjust) must never interleave
# with the adjust endpoints' base snapshot / apply in server/main.py.
ADJUST_LOCK = threading.Lock()


@dataclass
class Job:
    id: str
    kind: str            # "enhance" | "preset"
    total: int
    done: int
    status: str          # "running" | "done" | "error"
    results: list[dict]  # [{"id": image_id, "out_url": "/api/image/<id>?v=out", "log": {...}}]
    error: str | None


class JobStore:
    """Thread-safe in-memory job registry (threading.Lock)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}

    def create(self, kind: str, total: int) -> Job:
        job = Job(
            id=uuid.uuid4().hex,
            kind=kind,
            total=total,
            done=0,
            status="running",
            results=[],
            error=None,
        )
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def add_result(self, job_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.results.append(result)
                job.done += 1

    def record_failure(self, job_id: str, message: str) -> None:
        """Per-image failure: count it as processed, keep the first error message."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.done += 1
                if job.error is None:
                    job.error = message

    def finish(self, job_id: str) -> None:
        """Terminal state: "error" if any per-image failure was recorded, else "done"."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.status = "error" if job.error is not None else "done"

    def fail(self, job_id: str, message: str) -> None:
        """Abort the whole job (e.g. engine import failure)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.error = message
                job.status = "error"

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        """Consistent JSON-ready copy of a job for the polling endpoint."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                "id": job.id,
                "kind": job.kind,
                "total": job.total,
                "done": job.done,
                "status": job.status,
                "results": [dict(r) for r in job.results],
                "error": job.error,
            }


def submit_enhance(store: JobStore, ids: list[str], options: dict[str, Any]) -> Job:
    """Create an "enhance" job and queue it on the single-worker executor."""
    job = store.create("enhance", len(ids))
    _EXECUTOR.submit(_run_enhance, store, job.id, list(ids), dict(options))
    return job


def submit_preset(store: JobStore, ids: list[str], preset: dict[str, Any], strength: float) -> Job:
    """Create a "preset" job and queue it on the single-worker executor."""
    job = store.create("preset", len(ids))
    _EXECUTOR.submit(_run_preset, store, job.id, list(ids), dict(preset), float(strength))
    return job


def _run_enhance(store: JobStore, job_id: str, ids: list[str], options: dict[str, Any]) -> None:
    try:
        try:
            # Lazy engine import: server must start even if a heavy dep is broken.
            from engine.pipeline import EnhanceOptions, auto_enhance
        except Exception as exc:
            logger.exception("enhance job %s: engine import failed", job_id)
            store.fail(job_id, f"engine unavailable: {exc}")
            return
        valid = {f.name for f in dataclasses.fields(EnhanceOptions)}
        opts = EnhanceOptions(**{k: float(v) for k, v in options.items() if k in valid})
        for image_id in ids:
            try:
                img, src = _load_upload(image_id)
                out, log = auto_enhance(img, opts)
                with ADJUST_LOCK:
                    write_output(image_id, out, src)
                    clear_adjust(image_id)
                store.add_result(job_id, {
                    "id": image_id,
                    "out_url": f"/api/image/{image_id}?v=out",
                    "log": _json_safe(log),
                })
            except Exception as exc:  # one bad image must not abort the batch
                logger.exception("enhance job %s: image %s failed", job_id, image_id)
                store.record_failure(job_id, f"{image_id}: {exc}")
        store.finish(job_id)
    except Exception as exc:  # defensive: never leave a job stuck in "running"
        logger.exception("enhance job %s failed", job_id)
        store.fail(job_id, str(exc))


def _run_preset(
    store: JobStore, job_id: str, ids: list[str], preset: dict[str, Any], strength: float
) -> None:
    try:
        try:
            # Lazy engine import: server must start even if a heavy dep is broken.
            from engine.pipeline import apply_preset_to_image
        except Exception as exc:
            logger.exception("preset job %s: engine import failed", job_id)
            store.fail(job_id, f"engine unavailable: {exc}")
            return
        is_look = preset.get("kind") == "look"
        if is_look:
            from engine import looks  # lazy, like the pipeline import above
        for image_id in ids:
            try:
                img, src = _load_chain_source(image_id)
                if is_look:
                    out, log = looks.apply_look(img, str(preset.get("id", "")), strength)
                else:
                    out = apply_preset_to_image(img, preset, strength)
                    log = {
                        "preset_id": str(preset.get("id", "")),
                        "preset_name": str(preset.get("name", "")),
                        "strength": float(strength),
                    }
                with ADJUST_LOCK:
                    write_output(image_id, out, src)
                    clear_adjust(image_id)
                store.add_result(job_id, {
                    "id": image_id,
                    "out_url": f"/api/image/{image_id}?v=out",
                    "log": _json_safe(log),
                })
            except Exception as exc:  # one bad image must not abort the batch
                logger.exception("preset job %s: image %s failed", job_id, image_id)
                store.record_failure(job_id, f"{image_id}: {exc}")
        store.finish(job_id)
    except Exception as exc:  # defensive: never leave a job stuck in "running"
        logger.exception("preset job %s failed", job_id)
        store.fail(job_id, str(exc))


def _load_upload(image_id: str) -> tuple["np.ndarray", Path]:
    from engine.io_utils import load_image

    src = UPLOADS_DIR / f"{image_id}.jpg"
    if not src.exists():
        raise FileNotFoundError(f"upload not found: {image_id}")
    return load_image(src), src


def _load_chain_source(image_id: str) -> tuple["np.ndarray", Path]:
    """Preset jobs chain on top of an existing enhanced output when present,
    so 자동 보정 -> 프리셋 keeps the denoise/skin work instead of discarding it.
    EXIF still comes from the original upload (second tuple element).

    When manual-adjust state exists, the output IS a manual render; chain on
    the pre-manual base snapshot instead, so "auto edits reset manual edits"
    holds pixel-wise (the manual look must not get baked into the preset run)."""
    from engine.io_utils import load_image

    src = UPLOADS_DIR / f"{image_id}.jpg"
    if not src.exists():
        raise FileNotFoundError(f"upload not found: {image_id}")
    base = ADJUST_DIR / f"{image_id}_base.jpg"
    out = OUTPUTS_DIR / f"{image_id}.jpg"
    path = base if base.exists() else out if out.exists() else src
    return load_image(path), src


def clear_adjust(image_id: str) -> None:
    """Drop the manual-adjust state (params/base/preview) for an image
    (call while holding ADJUST_LOCK).

    Enhance/preset jobs call this after writing their output: the new output
    replaces the manual-adjust base, so stored slider values are stale —
    auto edits reset manual edits (manual fine-tune is the last step)."""
    for suffix in (".json", "_base.jpg", "_preview.jpg", "_origprev.jpg", "_origgeom.jpg"):
        path = ADJUST_DIR / f"{image_id}{suffix}"
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("could not delete adjust state: %s", path)


def write_output(image_id: str, img: "np.ndarray", src: Path) -> None:
    """Save output jpg (EXIF copied from src) + output thumb; invalidate framed cache.

    Public: the manual-adjust apply endpoint (server/main.py) reuses it."""
    from engine.io_utils import make_thumb, save_jpeg

    save_jpeg(img, OUTPUTS_DIR / f"{image_id}.jpg", src_path=src, quality=95)
    save_jpeg(make_thumb(img), THUMBS_DIR / f"{image_id}_out.jpg", src_path=None, quality=90)
    framed = OUTPUTS_DIR / f"{image_id}_framed.jpg"
    try:
        # DESIGN: writing a new output for id must delete data/outputs/<id>_framed.jpg.
        framed.unlink(missing_ok=True)
    except OSError:
        logger.warning("could not delete stale framed cache: %s", framed)


def _json_safe(obj: Any) -> Any:
    """Round-trip through JSON so stray numpy scalars in engine logs become plain floats."""
    try:
        return json.loads(json.dumps(obj, default=float))
    except (TypeError, ValueError):
        return {"repr": repr(obj)}
