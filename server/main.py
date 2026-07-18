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
META_PATH = DATA_DIR / "meta.json"
_ID_RE = re.compile(r"^[0-9a-f]{32}$")

app = FastAPI(title="leica-lab")

# Startup: runtime directories (DESIGN: data/uploads, data/outputs, data/thumbs,
# data/adjust, presets/).
for _d in (UPLOADS_DIR, OUTPUTS_DIR, THUMBS_DIR, ADJUST_DIR, PRESETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

store = JobStore()
_INDEX_LOCK = threading.Lock()
_META_LOCK = threading.Lock()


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


class DownloadItem(BaseModel):
    id: str
    frame: bool = False


class DownloadRequest(BaseModel):
    ids: list[str] = Field(default_factory=list)
    frame: bool = False
    # New options (all optional; defaults reproduce the legacy behavior):
    items: list[DownloadItem] | None = None   # per-photo frame choice; wins over ids
    quality: int = 95
    max_side: int = 0                          # 0 = keep original size


class AdjustRequest(BaseModel):
    id: str
    params: dict[str, float] = Field(default_factory=dict)
    geom: dict[str, Any] = Field(default_factory=dict)
    source: str = "base"    # "base" = after side; "orig" = before side (geometry only)


class WbSampleRequest(BaseModel):
    id: str
    x: float                # normalized click coords on the geometry-applied preview
    y: float
    geom: dict[str, Any] = Field(default_factory=dict)


class MetaRequest(BaseModel):
    rating: int | None = None       # 0..5 stars
    flag: str | None = None         # "" | "pick" | "reject"
    frame: bool | None = None       # per-photo Leica-frame choice for export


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


def _meta_read() -> dict[str, Any]:
    """Read the per-photo meta sidecar (call while holding _META_LOCK)."""
    try:
        data = json.loads(META_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception:
        logger.exception("meta.json unreadable, starting fresh")
        return {}


def _meta_write(meta: dict[str, Any]) -> None:
    """Atomically write the per-photo meta sidecar (call while holding _META_LOCK)."""
    tmp = META_PATH.with_name("meta.json.tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp.replace(META_PATH)


def _meta_clean(entry: Any) -> dict[str, Any]:
    """Normalize one meta entry: rating 0..5, flag ''|'pick'|'reject', frame bool."""
    e = entry if isinstance(entry, dict) else {}
    try:
        rating = max(0, min(5, int(e.get("rating", 0))))
    except (TypeError, ValueError):
        rating = 0
    flag = e.get("flag", "")
    if flag not in ("", "pick", "reject"):
        flag = ""
    return {"rating": rating, "flag": flag, "frame": bool(e.get("frame", False))}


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


def _read_adjust_state(image_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """(color params, geom dict) from the adjust sidecar; handles the legacy
    flat file format (color params only, no "params"/"geom" wrapper)."""
    data = _read_adjust_params(image_id)
    if data is None:
        return None, None
    if isinstance(data.get("params"), dict):
        geom = data.get("geom")
        return data["params"], geom if isinstance(geom, dict) else None
    return data, None


def _ensure_origprev(image_id: str) -> Path:
    """1024px preview copy of the ORIGINAL upload, for geometry-aligned
    before-side previews (call while holding jobs.ADJUST_LOCK)."""
    src = UPLOADS_DIR / f"{image_id}.jpg"
    prev = ADJUST_DIR / f"{image_id}_origprev.jpg"
    if not prev.exists():
        from engine import io_utils  # lazy
        img = io_utils.load_image(src)
        io_utils.save_jpeg(io_utils.make_thumb(img, max_side=_PREVIEW_MAX_SIDE),
                           prev, quality=92)
    return prev


def _ensure_origgeom(image_id: str) -> Path:
    """Full-res render of the ORIGINAL with the saved geometry, cached.

    The lightbox before-side must stay pixel-aligned with a cropped/rotated
    after-side, or the compare slider shows two different framings. Falls back
    to the plain original when no (non-identity) geometry is saved."""
    src = UPLOADS_DIR / f"{image_id}.jpg"
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"image not found: {image_id}")
    try:
        from engine import adjust, io_utils  # lazy
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"engine unavailable: {exc}") from exc
    _params, geom_raw = _read_adjust_state(image_id)
    geom = adjust.geom_from_dict(geom_raw)
    if adjust.geom_is_identity(geom):
        return src
    cache = ADJUST_DIR / f"{image_id}_origgeom.jpg"
    json_path = ADJUST_DIR / f"{image_id}.json"
    try:
        if (cache.exists() and json_path.exists()
                and cache.stat().st_mtime >= max(json_path.stat().st_mtime,
                                                 src.stat().st_mtime)):
            return cache
    except OSError:
        pass
    img = io_utils.load_image(src)
    out = adjust.apply_geometry(img, geom)
    io_utils.save_jpeg(out, cache, src_path=src, quality=95)
    return cache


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
    with _META_LOCK:
        meta_all = _meta_read()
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
            **_meta_clean(meta_all.get(image_id)),
        })
    return items


@app.post("/api/image/{image_id}/meta")
def set_meta(image_id: str, req: MetaRequest) -> dict[str, Any]:
    """Set rating / pick-reject flag / per-photo frame choice (partial update)."""
    _check_id(image_id)
    if not (UPLOADS_DIR / f"{image_id}.jpg").exists():
        raise HTTPException(status_code=404, detail=f"image not found: {image_id}")
    with _META_LOCK:
        meta_all = _meta_read()
        entry = _meta_clean(meta_all.get(image_id))
        if req.rating is not None:
            entry["rating"] = req.rating
        if req.flag is not None and req.flag in ("", "pick", "reject"):
            entry["flag"] = req.flag  # an invalid flag must not wipe a valid one
        if req.frame is not None:
            entry["frame"] = req.frame
        entry = _meta_clean(entry)
        meta_all[image_id] = entry
        _meta_write(meta_all)
    return entry


@app.delete("/api/image/{image_id}")
def delete_image(image_id: str) -> dict[str, bool]:
    """Remove one photo and every derived file (output, thumbs, frame cache,
    adjust state) plus its index/meta entries."""
    _check_id(image_id)
    src = UPLOADS_DIR / f"{image_id}.jpg"
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"image not found: {image_id}")
    with ADJUST_LOCK:
        jobs.clear_adjust(image_id)
        for path in (
            src,
            OUTPUTS_DIR / f"{image_id}.jpg",
            OUTPUTS_DIR / f"{image_id}_framed.jpg",
            THUMBS_DIR / f"{image_id}.jpg",
            THUMBS_DIR / f"{image_id}_out.jpg",
        ):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning("could not delete: %s", path)
    with _INDEX_LOCK:
        idx = _index_read()
        if image_id in idx:
            del idx[image_id]
            _index_write(idx)
    with _META_LOCK:
        meta_all = _meta_read()
        if image_id in meta_all:
            del meta_all[image_id]
            _meta_write(meta_all)
    return {"ok": True}


@app.get("/api/exif/{image_id}")
def get_exif(image_id: str) -> dict[str, Any]:
    """Shooting info from the original upload's EXIF (every field optional)."""
    _check_id(image_id)
    src = UPLOADS_DIR / f"{image_id}.jpg"
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"image not found: {image_id}")
    try:
        from engine import frame  # lazy
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"engine unavailable: {exc}") from exc
    return dataclasses.asdict(frame.read_exif_display(src))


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
    """User presets plus the built-in looks (film/photographer recipes)."""
    builtin: list[dict[str, Any]] = []
    try:
        from engine import looks  # lazy
        builtin = looks.list_looks()
    except Exception:
        logger.exception("built-in looks unavailable")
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
    return builtin + items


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
    if req.preset_id.startswith("look_"):
        try:
            from engine import looks  # lazy
        except Exception as exc:
            raise HTTPException(status_code=500,
                                detail=f"engine unavailable: {exc}") from exc
        if not looks.is_look_id(req.preset_id):
            raise HTTPException(status_code=404,
                                detail=f"look not found: {req.preset_id}")
        preset: dict[str, Any] = {"kind": "look", "id": req.preset_id}
    else:
        preset = _load_preset(req.preset_id)
    job = jobs.submit_preset(store, ids, preset, req.strength)
    return {"job_id": job.id}


@app.get("/api/adjust/{image_id}")
def adjust_get(image_id: str) -> dict[str, Any]:
    _check_id(image_id)
    params, geom = _read_adjust_state(image_id)
    return {"params": params, "geom": geom}


@app.post("/api/adjust/preview")
def adjust_preview(req: AdjustRequest) -> Response:
    """Fast slider feedback: render geometry + params on the downscaled base.

    source="orig" renders the before side instead: the ORIGINAL preview with
    the same geometry and NO color params, so the compare slider stays
    pixel-aligned while a crop is pending."""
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
        if req.source == "orig":
            img = io_utils.load_image(_ensure_origprev(req.id))
        else:
            img = io_utils.load_image(preview)
    out = adjust.apply_geometry(img, adjust.geom_from_dict(req.geom))
    if req.source != "orig":
        out, _log = adjust.manual_adjust(out, adjust.params_from_dict(req.params))
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise HTTPException(status_code=500, detail="preview encode failed")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/adjust/wb_sample")
def wb_sample(req: WbSampleRequest) -> dict[str, float]:
    """WB eyedropper: solve the temp/tint sliders that neutralize the clicked
    point. Sampling happens on the pre-color base (sliders are absolute)."""
    _require_uploads([req.id])
    try:
        from engine import adjust, io_utils
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"engine unavailable: {exc}") from exc
    with ADJUST_LOCK:
        _base, preview = _ensure_adjust_base(req.id)
        img = io_utils.load_image(preview)
    img = adjust.apply_geometry(img, adjust.geom_from_dict(req.geom))
    h, w = img.shape[:2]
    cx = max(0, min(w - 1, int(req.x * w)))
    cy = max(0, min(h - 1, int(req.y * h)))
    patch = img[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4]
    temp, tint = adjust.solve_wb_from_patch(patch)
    return {"temp": temp, "tint": tint}


@app.post("/api/adjust/apply")
def adjust_apply(req: AdjustRequest) -> dict[str, Any]:
    """Full-resolution render of the params on the base -> data/outputs/<id>.jpg."""
    _require_uploads([req.id])
    try:
        from engine import adjust, io_utils
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"engine unavailable: {exc}") from exc
    params = adjust.params_from_dict(req.params)
    geom = adjust.geom_from_dict(req.geom)
    try:
        with ADJUST_LOCK:
            base, _preview = _ensure_adjust_base(req.id)
            img = io_utils.load_image(base)
        out = adjust.apply_geometry(img, geom)          # full-res render, unlocked
        out, log = adjust.manual_adjust(out, params)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("adjust apply failed for %s", req.id)
        raise HTTPException(status_code=500, detail=f"adjust failed: {exc}") from exc
    log = {
        **log,
        "rot90": geom.rot90,
        "angle": round(geom.angle, 2),
        "crop": list(geom.crop) if geom.crop else None,
    }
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
        # Persist the canonical state (atomic) so the panel restores on reopen.
        state = {
            "params": dataclasses.asdict(params),
            "geom": None if adjust.geom_is_identity(geom) else {
                "rot90": geom.rot90,
                "angle": geom.angle,
                "crop": list(geom.crop) if geom.crop else None,
            },
        }
        path = ADJUST_DIR / f"{req.id}.json"
        tmp = path.with_name(f"{req.id}.json.tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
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
    elif v == "orig_geom":
        path = _ensure_origgeom(image_id)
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


def _build_zip(items: list[tuple[str, bool]], quality: int = 95, max_side: int = 0) -> Path:
    """Write the zip to a temp file (a 60MP-M11 batch in a BytesIO would be GBs of RAM).

    items are (image_id, framed) pairs. quality != 95 or max_side > 0 re-encodes
    each member (EXIF preserved from the original upload)."""
    quality = max(60, min(100, int(quality)))
    max_side = max(0, int(max_side))
    reencode = quality != 95 or max_side > 0
    with _INDEX_LOCK:
        idx = _index_read()
    tmp = DATA_DIR / f"_zip_{uuid.uuid4().hex}.zip"
    used: set[str] = set()
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
            for image_id, framed in items:
                _check_id(image_id)
                if framed:
                    path = _ensure_framed(image_id)
                else:
                    out_path = OUTPUTS_DIR / f"{image_id}.jpg"
                    orig_path = UPLOADS_DIR / f"{image_id}.jpg"
                    path = out_path if out_path.exists() else orig_path
                    if not path.exists():
                        raise HTTPException(status_code=404,
                                            detail=f"image not found: {image_id}")
                arc = _arcname(idx, image_id, framed, used)
                if not reencode:
                    zf.write(path, arcname=arc)
                    continue
                try:
                    import cv2  # lazy
                    from engine import io_utils
                except Exception as exc:
                    raise HTTPException(status_code=500,
                                        detail=f"engine unavailable: {exc}") from exc
                img = io_utils.load_image(path)
                h, w = img.shape[:2]
                if max_side and max(h, w) > max_side:
                    scale = max_side / max(h, w)
                    img = cv2.resize(img, (max(1, round(w * scale)),
                                           max(1, round(h * scale))),
                                     interpolation=cv2.INTER_AREA)
                member = DATA_DIR / f"_dl_{uuid.uuid4().hex}.jpg"
                try:
                    io_utils.save_jpeg(img, member,
                                       src_path=UPLOADS_DIR / f"{image_id}.jpg",
                                       quality=quality)
                    zf.write(member, arcname=arc)
                finally:
                    member.unlink(missing_ok=True)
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
    return _zip_response(_build_zip([(i, bool(frame)) for i in id_list]))


@app.post("/api/download")
def download_post(req: DownloadRequest) -> FileResponse:
    """POST variant: hundreds of ids overflow a GET request line (~16 KB limit).
    items (per-photo frame) wins over ids+frame when provided."""
    if req.items:
        pairs = [(it.id, it.frame) for it in req.items]
    else:
        pairs = [(i, req.frame) for i in req.ids]
    if not pairs:
        raise HTTPException(status_code=400, detail="ids is empty")
    return _zip_response(_build_zip(pairs, req.quality, req.max_side))


@app.get("/", include_in_schema=False)
def index_page() -> FileResponse:
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="web/index.html missing")
    return FileResponse(page, media_type="text/html")


# check_dir=False: the server must start even before web/ exists.
app.mount("/static", StaticFiles(directory=str(WEB_DIR), check_dir=False), name="static")
