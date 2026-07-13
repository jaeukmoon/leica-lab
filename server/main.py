"""FastAPI server for leica-lab (port 8791).

Serves the vanilla-JS frontend from web/ and exposes the REST API defined in
DESIGN.md. Engine modules (and PIL through them) are imported lazily inside
handlers so the server starts even when a heavy dependency is broken.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import re
import shutil
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from server import jobs
from server.jobs import (
    ADJUST_DIR,
    ADJUST_LOCK,
    DATA_DIR,
    OUTPUTS_DIR,
    PRESETS_DIR,
    THUMBS_DIR,
    UPLOADS_DIR,
    WEB_DIR,
    JobStore,
)

logger = logging.getLogger("leica")
logging.basicConfig(level=logging.INFO)

INDEX_PATH = UPLOADS_DIR / "index.json"
_ID_RE = re.compile(r"^[0-9a-f]{32}$")

app = FastAPI(title="leica-lab")

# Startup: runtime directories (DESIGN: data/uploads, data/outputs, data/thumbs,
# data/adjust, presets/).
for _d in (UPLOADS_DIR, OUTPUTS_DIR, THUMBS_DIR, ADJUST_DIR, PRESETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

store = JobStore()
_INDEX_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class EnhanceRequest(BaseModel):
    ids: list[str]
    options: dict[str, float] = Field(default_factory=dict)


class PresetCreateRequest(BaseModel):
    name: str
    ref_ids: list[str]


class PresetApplyRequest(BaseModel):
    ids: list[str]
    preset_id: str
    strength: float = 1.0


class DownloadRequest(BaseModel):
    ids: list[str]
    frame: bool = False


class AdjustRequest(BaseModel):
    id: str
    params: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_id(value: str) -> str:
    if not _ID_RE.match(value):
        raise HTTPException(status_code=400, detail=f"malformed id: {value}")
    return value


def _require_uploads(ids: list[str]) -> list[str]:
    if not ids:
        raise HTTPException(status_code=400, detail="ids is empty")
    for image_id in ids:
        _check_id(image_id)
        if not (UPLOADS_DIR / f"{image_id}.jpg").exists():
            raise HTTPException(status_code=404, detail=f"image not found: {image_id}")
    return ids


def _sanitize_name(raw: str | None) -> str:
    """Basename only, filesystem/zip-safe characters (unicode word chars kept)."""
    name = (raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^\w.\- ()\[\]]", "_", name).strip(" .")
    return name or "image.jpg"


def _is_jpeg(data: bytes) -> bool:
    return data[:3] == b"\xff\xd8\xff"


def _index_read() -> dict[str, Any]:
    """Read the uploads sidecar index (call while holding _INDEX_LOCK)."""
    try:
        data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception:
        logger.exception("index.json unreadable, starting fresh")
        return {}


def _index_write(idx: dict[str, Any]) -> None:
    """Atomically write the uploads sidecar index (call while holding _INDEX_LOCK)."""
    tmp = INDEX_PATH.with_name("index.json.tmp")
    tmp.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    tmp.replace(INDEX_PATH)


def _reencode_to_jpeg(data: bytes, dest: Path, name: str) -> None:
    """Re-encode a non-JPEG upload to JPEG q97, preserving EXIF/ICC where possible."""
    try:
        from PIL import Image  # lazy
        with Image.open(io.BytesIO(data)) as im:
            exif = im.info.get("exif")
            icc = im.info.get("icc_profile")
            rgb = im.convert("RGB")
            kwargs: dict[str, Any] = {"quality": 97}
            if exif:
                kwargs["exif"] = exif
            if icc:
                kwargs["icc_profile"] = icc
            rgb.save(dest, "JPEG", **kwargs)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"unsupported image: {name}") from exc


def _register_image(image_id: str, name: str, src: Path) -> dict[str, Any]:
    """Make the thumbnail, record name/dims in index.json, return the API entry."""
    try:
        from engine import io_utils  # lazy
    except Exception as exc:
        src.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"engine unavailable: {exc}") from exc
    try:
        img = io_utils.load_image(src)  # BGR uint8, EXIF orientation applied
    except Exception as exc:
        src.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"cannot decode image: {name}") from exc
    h, w = int(img.shape[0]), int(img.shape[1])
    io_utils.save_jpeg(io_utils.make_thumb(img), THUMBS_DIR / f"{image_id}.jpg", quality=90)
    with _INDEX_LOCK:
        idx = _index_read()
        idx[image_id] = {"name": name, "w": w, "h": h}
        _index_write(idx)
    return {
        "id": image_id,
        "name": name,
        "w": w,
        "h": h,
        "thumb": f"/api/image/{image_id}?v=thumb",
    }


def _probe_size(path: Path) -> tuple[int, int]:
    """Header-only (w, h) probe for files missing from index.json; orientation-aware."""
    try:
        from PIL import Image  # lazy
        with Image.open(path) as im:
            w, h = im.size
            try:
                orientation = im.getexif().get(0x0112)
            except Exception:
                orientation = None
            if orientation in (5, 6, 7, 8):
                w, h = h, w
            return int(w), int(h)
    except Exception:
        return 0, 0


def _load_preset(preset_id: str) -> dict[str, Any]:
    _check_id(preset_id)
    path = PRESETS_DIR / f"{preset_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"preset not found: {preset_id}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"preset unreadable: {preset_id}") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=500, detail=f"preset invalid: {preset_id}")
    return data


def _ensure_framed(image_id: str) -> Path:
    """Render (or reuse) the cached Leica-frame version of the output-or-original."""
    cache = OUTPUTS_DIR / f"{image_id}_framed.jpg"
    src = UPLOADS_DIR / f"{image_id}.jpg"
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"image not found: {image_id}")
    out_path = OUTPUTS_DIR / f"{image_id}.jpg"
    base_path = out_path if out_path.exists() else src
    try:
        # mtime check, not bare exists(): on Windows the stale-cache unlink in
        # jobs.write_output can fail while the framed file is open (FileResponse
        # streaming, AV scan), which would otherwise pin the pre-edit frame forever.
        if cache.exists() and cache.stat().st_mtime >= base_path.stat().st_mtime:
            return cache
    except OSError:
        pass
    try:
        from engine import frame, io_utils  # lazy
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"engine unavailable: {exc}") from exc
    try:
        base = io_utils.load_image(base_path)
        exif = frame.read_exif_display(src)
        framed = frame.add_leica_frame(base, exif)
        io_utils.save_jpeg(framed, cache, src_path=src, quality=95)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("framed render failed for %s", image_id)
        raise HTTPException(status_code=500, detail=f"frame render failed: {exc}") from exc
    return cache


_PREVIEW_MAX_SIDE = 1024


def _ensure_adjust_base(image_id: str) -> tuple[Path, Path]:
    """Snapshot the manual-adjust base (current output, else the original) and
    a downscaled preview copy; return (base_path, preview_path)
    (call while holding jobs.ADJUST_LOCK — it excludes jobs.clear_adjust, so a
    finishing enhance/preset job cannot interleave with the snapshot).

    Slider values are ABSOLUTE relative to this base (re-adjusting never
    compounds), so the snapshot is captured once and only refreshed after
    jobs.clear_adjust() removed it (i.e. after an enhance/preset job)."""
    src = UPLOADS_DIR / f"{image_id}.jpg"
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"image not found: {image_id}")
    base = ADJUST_DIR / f"{image_id}_base.jpg"
    preview = ADJUST_DIR / f"{image_id}_preview.jpg"
    if not base.exists():
        out_path = OUTPUTS_DIR / f"{image_id}.jpg"
        tmp = base.with_name(f"{image_id}_base.jpg.tmp")
        shutil.copy2(out_path if out_path.exists() else src, tmp)
        tmp.replace(base)
    if not preview.exists():
        try:
            from engine import io_utils  # lazy
        except Exception as exc:
            raise HTTPException(status_code=500,
                                detail=f"engine unavailable: {exc}") from exc
        img = io_utils.load_image(base)
        io_utils.save_jpeg(io_utils.make_thumb(img, max_side=_PREVIEW_MAX_SIDE),
                           preview, quality=92)
    return base, preview


def _read_adjust_params(image_id: str) -> dict[str, Any] | None:
    """Stored slider values for an image, or None if never applied."""
    path = ADJUST_DIR / f"{image_id}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except FileNotFoundError:
        return None
    except Exception:
        logger.exception("adjust params unreadable: %s", image_id)
        return None


def _arcname(idx: dict[str, Any], image_id: str, framed: bool, used: set[str]) -> str:
    """Unique zip member name from the original filename (fallback: image id)."""
    meta = idx.get(image_id)
    raw = meta.get("name") if isinstance(meta, dict) else None
    stem = Path(_sanitize_name(str(raw))).stem if raw else image_id
    if framed:
        stem = f"{stem}_framed"
    candidate = f"{stem}.jpg"
    n = 2
    while candidate in used:
        candidate = f"{stem}_{n}.jpg"
        n += 1
    used.add(candidate)
    return candidate


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/upload")
def upload_images(files: list[UploadFile] = File(...)) -> list[dict[str, Any]]:
    if not files:
        raise HTTPException(status_code=400, detail="no files uploaded")
    results: list[dict[str, Any]] = []
    failures: list[str] = []
    for f in files:
        # Per-file isolation: one corrupt file must not hide the good ones
        # (they were already saved and would reappear as ghosts after refresh).
        name = _sanitize_name(f.filename)
        try:
            data = f.file.read()
            if not data:
                raise ValueError("empty file")
            image_id = uuid.uuid4().hex
            dest = UPLOADS_DIR / f"{image_id}.jpg"
            if _is_jpeg(data):
                dest.write_bytes(data)  # keep original bytes (DESIGN)
            else:
                _reencode_to_jpeg(data, dest, name)
            results.append(_register_image(image_id, name, dest))
        except HTTPException as exc:
            failures.append(f"{name}: {exc.detail}")
        except Exception as exc:
            failures.append(f"{name}: {exc}")
    if failures:
        logger.warning("upload: %d file(s) failed: %s", len(failures), failures)
        if not results:
            raise HTTPException(status_code=400, detail="; ".join(failures[:5]))
    return results


@app.get("/api/images")
def list_images() -> list[dict[str, Any]]:
    """Rebuild the inventory from disk; names come from the index.json sidecar."""
    with _INDEX_LOCK:
        idx = _index_read()
    paths = [p for p in UPLOADS_DIR.glob("*.jpg") if _ID_RE.match(p.stem)]
    paths.sort(key=lambda p: p.stat().st_mtime)
    items: list[dict[str, Any]] = []
    for p in paths:
        image_id = p.stem
        meta = idx.get(image_id)
        meta = meta if isinstance(meta, dict) else {}
        name = str(meta.get("name") or f"{image_id}.jpg")
        w, h = meta.get("w"), meta.get("h")
        if not (isinstance(w, int) and isinstance(h, int)):
            w, h = _probe_size(p)
        items.append({
            "id": image_id,
            "name": name,
            "w": w,
            "h": h,
            "thumb": f"/api/image/{image_id}?v=thumb",
            "has_out": (OUTPUTS_DIR / f"{image_id}.jpg").exists(),
        })
    return items


@app.post("/api/enhance")
def enhance(req: EnhanceRequest) -> dict[str, str]:
    ids = _require_uploads(req.ids)
    job = jobs.submit_enhance(store, ids, dict(req.options))
    return {"job_id": job.id}


@app.post("/api/preset/create")
def preset_create(req: PresetCreateRequest) -> dict[str, Any]:
    ids = _require_uploads(req.ref_ids)
    try:
        from engine import io_utils  # lazy
        from engine import preset as preset_mod
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"engine unavailable: {exc}") from exc
    try:
        refs = [io_utils.load_image(UPLOADS_DIR / f"{i}.jpg") for i in ids]
        preset = preset_mod.fit_preset(refs, req.name.strip() or "preset")
        preset_id = preset_mod.save_preset(preset, PRESETS_DIR)
    except Exception as exc:
        logger.exception("preset fit failed")
        raise HTTPException(status_code=500, detail=f"preset fit failed: {exc}") from exc
    try:
        io_utils.save_jpeg(io_utils.make_thumb(refs[0]),
                           PRESETS_DIR / f"{preset_id}_thumb.jpg", quality=90)
    except Exception:
        logger.exception("preset thumb failed for %s", preset_id)
    return _load_preset(preset_id)


@app.get("/api/presets")
def presets_list() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in PRESETS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("skipping unreadable preset file: %s", path.name)
            continue
        if not isinstance(data, dict):
            continue
        preset_id = str(data.get("id") or path.stem)
        thumb_file = PRESETS_DIR / f"{preset_id}_thumb.jpg"
        items.append({
            "id": preset_id,
            "name": str(data.get("name", "")),
            "created": str(data.get("created", "")),
            "thumb": f"/api/preset/{preset_id}/thumb" if thumb_file.exists() else None,
        })
    items.sort(key=lambda d: str(d["created"]))
    return items


@app.get("/api/preset/{preset_id}/thumb")
def preset_thumb(preset_id: str) -> FileResponse:
    _check_id(preset_id)
    path = PRESETS_DIR / f"{preset_id}_thumb.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"preset thumb not found: {preset_id}")
    return FileResponse(path, media_type="image/jpeg")


@app.delete("/api/preset/{preset_id}")
def preset_delete(preset_id: str) -> dict[str, bool]:
    _check_id(preset_id)
    path = PRESETS_DIR / f"{preset_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"preset not found: {preset_id}")
    path.unlink()
    (PRESETS_DIR / f"{preset_id}_thumb.jpg").unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/preset/apply")
def preset_apply(req: PresetApplyRequest) -> dict[str, str]:
    ids = _require_uploads(req.ids)
    preset = _load_preset(req.preset_id)
    job = jobs.submit_preset(store, ids, preset, req.strength)
    return {"job_id": job.id}


@app.get("/api/adjust/{image_id}")
def adjust_get(image_id: str) -> dict[str, Any]:
    _check_id(image_id)
    return {"params": _read_adjust_params(image_id)}


@app.post("/api/adjust/preview")
def adjust_preview(req: AdjustRequest) -> Response:
    """Fast slider feedback: render the params on the downscaled base copy."""
    _require_uploads([req.id])
    try:
        import cv2  # lazy
        from engine import adjust, io_utils
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"engine unavailable: {exc}") from exc
    # Snapshot + read under the lock: a finishing job's clear_adjust must not
    # delete the preview copy between the two.
    with ADJUST_LOCK:
        _base, preview = _ensure_adjust_base(req.id)
        img = io_utils.load_image(preview)
    out, _log = adjust.manual_adjust(img, adjust.params_from_dict(req.params))
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise HTTPException(status_code=500, detail="preview encode failed")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/adjust/apply")
def adjust_apply(req: AdjustRequest) -> dict[str, Any]:
    """Full-resolution render of the params on the base -> data/outputs/<id>.jpg."""
    _require_uploads([req.id])
    try:
        from engine import adjust, io_utils
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"engine unavailable: {exc}") from exc
    params = adjust.params_from_dict(req.params)
    try:
        with ADJUST_LOCK:
            base, _preview = _ensure_adjust_base(req.id)
            img = io_utils.load_image(base)
        out, log = adjust.manual_adjust(img, params)  # full-res render, unlocked
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("adjust apply failed for %s", req.id)
        raise HTTPException(status_code=500, detail=f"adjust failed: {exc}") from exc
    with ADJUST_LOCK:
        # An enhance/preset job may have finished during the render and reset
        # the manual state; its fresh output must win over this stale render.
        if not base.exists():
            raise HTTPException(status_code=409,
                                detail="adjust base was reset by a job; re-adjust")
        try:
            jobs.write_output(req.id, out, UPLOADS_DIR / f"{req.id}.jpg")
        except Exception as exc:
            logger.exception("adjust write failed for %s", req.id)
            raise HTTPException(status_code=500, detail=f"adjust failed: {exc}") from exc
        # Persist the canonical slider values (atomic) so the panel restores on reopen.
        path = ADJUST_DIR / f"{req.id}.json"
        tmp = path.with_name(f"{req.id}.json.tmp")
        tmp.write_text(json.dumps(dataclasses.asdict(params)), encoding="utf-8")
        tmp.replace(path)
    return {"ok": True, "out_url": f"/api/image/{req.id}?v=out", "log": log}


@app.get("/api/job/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    snap = store.snapshot(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"job not found: {job_id}")
    return snap


@app.get("/api/image/{image_id}")
def get_image(image_id: str, v: str = "orig") -> FileResponse:
    _check_id(image_id)
    if v == "framed":
        path = _ensure_framed(image_id)
    elif v == "orig":
        path = UPLOADS_DIR / f"{image_id}.jpg"
    elif v == "out":
        path = OUTPUTS_DIR / f"{image_id}.jpg"
    elif v == "thumb":
        path = THUMBS_DIR / f"{image_id}.jpg"
    elif v == "out_thumb":
        path = THUMBS_DIR / f"{image_id}_out.jpg"
    else:
        raise HTTPException(status_code=400, detail=f"unknown variant: {v}")
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"image not found: {image_id} ({v})")
    return FileResponse(path, media_type="image/jpeg")


def _build_zip(id_list: list[str], frame: bool) -> Path:
    """Write the zip to a temp file (a 60MP-M11 batch in a BytesIO would be GBs of RAM)."""
    with _INDEX_LOCK:
        idx = _index_read()
    tmp = DATA_DIR / f"_zip_{uuid.uuid4().hex}.zip"
    used: set[str] = set()
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
            for image_id in id_list:
                _check_id(image_id)
                if frame:
                    path = _ensure_framed(image_id)
                else:
                    out_path = OUTPUTS_DIR / f"{image_id}.jpg"
                    orig_path = UPLOADS_DIR / f"{image_id}.jpg"
                    path = out_path if out_path.exists() else orig_path
                    if not path.exists():
                        raise HTTPException(status_code=404,
                                            detail=f"image not found: {image_id}")
                zf.write(path, arcname=_arcname(idx, image_id, frame, used))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def _zip_response(tmp: Path) -> FileResponse:
    return FileResponse(
        tmp,
        media_type="application/zip",
        filename="leica-lab.zip",
        background=BackgroundTask(lambda: tmp.unlink(missing_ok=True)),
    )


@app.get("/api/download")
def download(ids: str, frame: int = 0) -> FileResponse:
    id_list = [s for s in (t.strip() for t in ids.split(",")) if s]
    if not id_list:
        raise HTTPException(status_code=400, detail="ids is empty")
    return _zip_response(_build_zip(id_list, bool(frame)))


@app.post("/api/download")
def download_post(req: DownloadRequest) -> FileResponse:
    """POST variant: hundreds of ids overflow a GET request line (~16 KB limit)."""
    if not req.ids:
        raise HTTPException(status_code=400, detail="ids is empty")
    return _zip_response(_build_zip(list(req.ids), req.frame))


@app.get("/", include_in_schema=False)
def index_page() -> FileResponse:
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="web/index.html missing")
    return FileResponse(page, media_type="text/html")


# check_dir=False: the server must start even before web/ exists.
app.mount("/static", StaticFiles(directory=str(WEB_DIR), check_dir=False), name="static")
