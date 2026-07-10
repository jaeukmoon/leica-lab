"""Face detection + landmarks + skin masks.

Primary detector: mediapipe FaceMesh (heavy import, lazy). Fallback on ANY
mediapipe failure (import or inference): OpenCV YuNet ONNX via
models.download.ensure_weights. Detection runs on a <=1024 px copy of the
image; boxes/landmarks are scaled back to full resolution.

Color-space convention for this module: the YCrCb skin-color likelihood is
computed on the ORIGINAL uint8 BGR image with cv2.cvtColor(..., BGR2YCrCb),
i.e. Y in [0, 255] and Cr/Cb offset by +128 (uint8 convention). The skin
ranges Cr in [133, 180] and Cb in [77, 127] are defined on that scale.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger("leica")

_DETECT_MAX_SIDE: int = 1024
_MAX_FACES: int = 8
_MIN_DETECTION_CONFIDENCE: float = 0.5

_SKIN_CR_LO: float = 133.0
_SKIN_CR_HI: float = 180.0
_SKIN_CB_LO: float = 77.0
_SKIN_CB_HI: float = 127.0
_SKIN_SOFT: float = 8.0  # soft-edge ramp width, uint8 chroma units

_YUNET_WEIGHTS: str = "face_detection_yunet_2023mar.onnx"
_YUNET_SCORE_THRESHOLD: float = 0.6
_YUNET_NMS_THRESHOLD: float = 0.3
_YUNET_TOP_K: int = 5000


@dataclass
class FaceInfo:
    box: tuple[int, int, int, int]  # x, y, w, h in full-resolution pixels
    skin_mask: np.ndarray | None  # float32 HxW in [0, 1], feathered; None if landmarks failed


def detect_faces(img: np.ndarray) -> list[FaceInfo]:
    """Detect faces in a BGR uint8 image and build per-face feathered skin masks.

    mediapipe FaceMesh is the primary path; any mediapipe failure falls back to
    YuNet (boxes + ellipse-based masks). Returns [] when nothing is found or
    both detectors fail (never raises).
    """
    small, scale = _downscale_for_detection(img)
    try:
        faces = _detect_mediapipe(small, img)
    except Exception:
        logger.warning("mediapipe face detection failed; falling back to YuNet", exc_info=True)
        try:
            faces = _detect_yunet(small, scale, img)
        except Exception:
            logger.warning("YuNet fallback failed; returning no faces", exc_info=True)
            return []
    logger.debug("detect_faces: %d face(s) found", len(faces))
    return faces


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def _downscale_for_detection(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (detection copy with long side <= 1024, scale small/full)."""
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= _DETECT_MAX_SIDE:
        return img, 1.0
    scale = _DETECT_MAX_SIDE / float(long_side)
    small = cv2.resize(
        img,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return small, scale


def _soft_range(x: np.ndarray, lo: float, hi: float, soft: float) -> np.ndarray:
    """Trapezoid membership: 1 inside [lo, hi], linear falloff over `soft` outside."""
    up = np.clip((x - (lo - soft)) / soft, 0.0, 1.0)
    down = np.clip(((hi + soft) - x) / soft, 0.0, 1.0)
    return (up * down).astype(np.float32)


def _skin_likelihood(img: np.ndarray) -> np.ndarray:
    """Per-pixel YCrCb skin-color likelihood, float32 HxW in [0, 1]."""
    # uint8 BGR -> uint8 YCrCb: Y in [0, 255], Cr/Cb offset by +128 (uint8 convention)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1].astype(np.float32)
    cb = ycrcb[:, :, 2].astype(np.float32)
    return _soft_range(cr, _SKIN_CR_LO, _SKIN_CR_HI, _SKIN_SOFT) * _soft_range(
        cb, _SKIN_CB_LO, _SKIN_CB_HI, _SKIN_SOFT
    )


def _odd(k: int) -> int:
    return k if k % 2 == 1 else k + 1


def _clip_box(
    x0f: float, y0f: float, x1f: float, y1f: float, iw: int, ih: int
) -> tuple[int, int, int, int]:
    """Clip a float rectangle to image bounds; returns (x, y, w, h) with w,h >= 1."""
    x0 = max(0, min(iw - 1, int(np.floor(x0f))))
    y0 = max(0, min(ih - 1, int(np.floor(y0f))))
    x1 = max(x0 + 1, min(iw, int(np.ceil(x1f))))
    y1 = max(y0 + 1, min(ih, int(np.ceil(y1f))))
    return x0, y0, x1 - x0, y1 - y0


def _finish_mask(
    mask_u8: np.ndarray, box: tuple[int, int, int, int], likelihood: np.ndarray
) -> np.ndarray:
    """Feather a binary mask (Gaussian, kernel ~ face_width/8) and weight by skin likelihood."""
    x, y, w, h = box
    m = mask_u8.astype(np.float32) / 255.0
    k = _odd(max(3, int(round(w / 8.0))))
    ih, iw = m.shape
    # blur only around the face box (all mask energy lives there); pad by the kernel size
    x0 = max(0, x - k)
    y0 = max(0, y - k)
    x1 = min(iw, x + w + k)
    y1 = min(ih, y + h + k)
    m[y0:y1, x0:x1] = cv2.GaussianBlur(m[y0:y1, x0:x1], (k, k), 0)
    m *= likelihood
    return np.clip(m, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# mediapipe path
# ---------------------------------------------------------------------------

def _component_nodes(adj: dict[int, list[int]], start: int) -> set[int]:
    """Nodes of the connected component containing `start`."""
    comp = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for nb in adj[node]:
            if nb not in comp:
                comp.add(nb)
                stack.append(nb)
    return comp


def _ordered_components(
    connections: frozenset[tuple[int, int]]
) -> list[tuple[list[int], bool]]:
    """Order a mediapipe connection set ((start, end) index pairs) into polylines.

    Returns one (ordered landmark indices, is_closed) per connected component.
    Treats edges as undirected. Closed cycles (face oval, eyes, lips) come back
    in loop order; open chains (eyebrows) come back endpoint-to-endpoint.
    """
    adj: dict[int, list[int]] = {}
    for a, b in connections:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    unused: set[tuple[int, int]] = {
        (min(int(a), int(b)), max(int(a), int(b))) for a, b in connections
    }
    seen: set[int] = set()
    components: list[tuple[list[int], bool]] = []
    for node in sorted(adj):
        if node in seen:
            continue
        comp = _component_nodes(adj, node)
        seen |= comp
        endpoints = sorted(n for n in comp if len(adj[n]) == 1)
        start = endpoints[0] if endpoints else min(comp)
        order = [start]
        closed = False
        cur = start
        while True:
            nxt: int | None = None
            for nb in adj[cur]:
                edge = (min(cur, nb), max(cur, nb))
                if edge in unused:
                    unused.discard(edge)
                    nxt = nb
                    break
            if nxt is None:
                break
            if nxt == start:
                closed = True
                break
            order.append(nxt)
            cur = nxt
        components.append((order, closed))
    return components


def _fill_components(
    mask: np.ndarray,
    components: list[tuple[list[int], bool]],
    pts: np.ndarray,
    value: int,
) -> None:
    """fillPoly each ordered component. Open chains (eyebrows) use their convex hull."""
    for order, closed in components:
        if len(order) < 3:
            continue
        p = pts[order]
        if not closed:
            p = cv2.convexHull(p.astype(np.float32)).reshape(-1, 2)
        poly = np.round(p).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [poly], value)


def _detect_mediapipe(small: np.ndarray, full: np.ndarray) -> list[FaceInfo]:
    """FaceMesh landmarks -> boxes + polygon skin masks at full resolution."""
    import mediapipe as mp  # heavy import, lazy per contract

    face_mesh = mp.solutions.face_mesh
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    with face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=_MAX_FACES,
        refine_landmarks=False,
        min_detection_confidence=_MIN_DETECTION_CONFIDENCE,
    ) as mesh:
        result = mesh.process(rgb)
    if not result.multi_face_landmarks:
        return []

    oval_comps = _ordered_components(face_mesh.FACEMESH_FACE_OVAL)
    exclusion_comps = [
        _ordered_components(s)
        for s in (
            face_mesh.FACEMESH_LIPS,
            face_mesh.FACEMESH_LEFT_EYE,
            face_mesh.FACEMESH_RIGHT_EYE,
        )
    ]
    # Each eyebrow set is two open polylines (upper/lower brow edge); hulled
    # separately they are thin slivers that exclude almost nothing. Exclude one
    # convex hull over the union of each set's points instead.
    eyebrow_indices = [
        sorted({i for pair in s for i in pair})
        for s in (face_mesh.FACEMESH_LEFT_EYEBROW, face_mesh.FACEMESH_RIGHT_EYEBROW)
    ]
    oval_indices = sorted({i for comp, _ in oval_comps for i in comp})

    ih, iw = full.shape[:2]
    likelihood: np.ndarray | None = None
    faces: list[FaceInfo] = []
    for landmarks in result.multi_face_landmarks:
        # normalized landmark coords are relative to the frame -> map straight to full res
        pts = np.array(
            [[lm.x * iw, lm.y * ih] for lm in landmarks.landmark], dtype=np.float32
        )
        oval_pts = pts[oval_indices]
        box = _clip_box(
            float(oval_pts[:, 0].min()),
            float(oval_pts[:, 1].min()),
            float(oval_pts[:, 0].max()),
            float(oval_pts[:, 1].max()),
            iw,
            ih,
        )
        mask: np.ndarray | None
        try:
            if likelihood is None:
                likelihood = _skin_likelihood(full)
            raw = np.zeros((ih, iw), dtype=np.uint8)
            _fill_components(raw, oval_comps, pts, 255)
            for comps in exclusion_comps:
                _fill_components(raw, comps, pts, 0)
            for idxs in eyebrow_indices:
                hull = cv2.convexHull(pts[idxs].astype(np.float32)).reshape(-1, 2)
                cv2.fillPoly(raw, [np.round(hull).astype(np.int32).reshape(-1, 1, 2)], 0)
            mask = _finish_mask(raw, box, likelihood)
        except Exception:
            logger.warning("skin mask construction failed for one face", exc_info=True)
            mask = None
        faces.append(FaceInfo(box=box, skin_mask=mask))
    return faces


# ---------------------------------------------------------------------------
# YuNet fallback
# ---------------------------------------------------------------------------

def _detect_yunet(small: np.ndarray, scale: float, full: np.ndarray) -> list[FaceInfo]:
    """YuNet ONNX boxes; skin mask = YCrCb likelihood inside the inscribed box ellipse."""
    from models.download import ensure_weights  # lazy: may download on first use

    weights = ensure_weights(_YUNET_WEIGHTS)
    sh, sw = small.shape[:2]
    detector = cv2.FaceDetectorYN_create(
        str(weights),
        "",
        (sw, sh),
        _YUNET_SCORE_THRESHOLD,
        _YUNET_NMS_THRESHOLD,
        _YUNET_TOP_K,
    )
    detector.setInputSize((sw, sh))
    _, dets = detector.detect(small)
    if dets is None or len(dets) == 0:
        return []

    ih, iw = full.shape[:2]
    likelihood = _skin_likelihood(full)
    faces: list[FaceInfo] = []
    for det in dets[:_MAX_FACES]:
        x = float(det[0]) / scale
        y = float(det[1]) / scale
        w = float(det[2]) / scale
        h = float(det[3]) / scale
        box = _clip_box(x, y, x + w, y + h, iw, ih)
        try:
            mask = _ellipse_skin_mask(box, likelihood)
        except Exception:
            logger.warning("YuNet skin mask construction failed for one face", exc_info=True)
            mask = None
        faces.append(FaceInfo(box=box, skin_mask=mask))
    return faces


def _ellipse_skin_mask(
    box: tuple[int, int, int, int], likelihood: np.ndarray
) -> np.ndarray:
    """Feathered skin mask from the inscribed ellipse of a face box."""
    x, y, w, h = box
    ih, iw = likelihood.shape
    raw = np.zeros((ih, iw), dtype=np.uint8)
    center = (int(round(x + w / 2.0)), int(round(y + h / 2.0)))
    axes = (max(1, int(round(w / 2.0))), max(1, int(round(h / 2.0))))
    cv2.ellipse(raw, center, axes, 0, 0, 360, 255, -1)
    return _finish_mask(raw, box, likelihood)
