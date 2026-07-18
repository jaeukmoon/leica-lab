# leica-lab — Design Contract

Personal AI photo retouching web app for Leica M JPGs. Local-only web app (FastAPI + vanilla JS).
Three core features:

1. **Auto enhance**: exposure / contrast / highlights / shadows / white balance / denoise (low-light) /
   skin tone unification / skin smoothing — one click, batch. Must PRESERVE the Leica color character:
   luminance-first edits, gentle chroma, never full histogram equalization, no hue rotation except WB.
2. **Preset (tone transfer)**: user uploads reference photo(s) with a desired look → fit a reusable
   preset → apply to a batch with a strength slider, consistent look across the batch.
   Plus **built-in looks** (engine/looks.py): fixed film/photographer recipes (Portra 400,
   Kodak Gold 200, Fuji Pro 400H, CineStill 800T, Tri-X 400, Cartier-Bresson, Ansel Adams,
   Moriyama, Saul Leiter, Eggleston) listed in the same preset dropdown and applied through
   the same job pipeline.
3. **Manual adjust**: Lightroom-style basic panel per photo — exposure / contrast / highlights /
   shadows / whites / blacks / temp / tint / vibrance / saturation sliders plus finishing
   (sharpen / grain / vignette), geometry (90° rotate / straighten / crop) and a WB eyedropper,
   all with live preview. Non-destructive within itself: sliders are ABSOLUTE values on a
   snapshotted base (re-adjusting never compounds); an enhance/preset job resets the manual state.
4. **Editing workflow**: selection model (checkbox/Shift/Ctrl) so every action can target a
   subset, star ratings + pick/reject culling with filters, per-photo delete, lightbox with
   keyboard navigation / hold-`\` compare / wheel zoom+pan / histogram + clipping warning,
   settings copy-paste + batch sync, and an export dialog (quality / long-edge resize /
   per-photo Leica frame).

Target machines: Windows (GTX 1080 Ti, CUDA) and macOS (M-series, MPS). Python 3.11. Device auto-detect.

## Repo layout

```
leica-lab/
  DESIGN.md               # this contract
  README.md
  requirements.txt
  run.bat / run.sh        # launch: uvicorn server.main:app --port 8791
  server/
    __init__.py
    main.py               # FastAPI app + static mount + REST endpoints
    jobs.py               # in-memory job store + background batch processing
  engine/
    __init__.py
    io_utils.py           # image load/save, EXIF handling, thumbnails
    device.py             # torch device autodetect + lazy import
    analysis.py           # image statistics (luma percentiles, noise sigma, sat stats)
    tone.py               # auto exposure/contrast/highlight/shadow (adaptive tone curve)
    adjust.py             # manual adjustments (Lightroom-style basic panel)
    wb.py                 # auto white balance
    denoise.py            # SCUNet (torch) tile-based + classical fallback
    face.py               # face detection + landmarks + skin mask (mediapipe, YuNet fallback)
    skin.py               # skin smoothing (frequency separation) + skin tone unify
    preset.py             # preset fit from references + apply with strength
    looks.py              # built-in looks: film stocks + photographer styles
    pipeline.py           # orchestration: auto_enhance(), apply_preset()
  models/
    download.py           # fetch model weights (SCUNet .pth, YuNet .onnx) with size check
    (weights land here — gitignored)
  web/
    index.html  app.js  style.css   # single page, no build step, no CDN
  presets/                # saved presets: <id>.json (+ <id>_thumb.jpg)
  data/                   # runtime: uploads/<id>.jpg, outputs/<id>.jpg, thumbs/, meta.json,
                          #          adjust/<id>{.json,_base.jpg,_preview.jpg,_origprev.jpg,
                          #          _origgeom.jpg} (gitignored)
  tests/
    smoke.py              # e2e smoke on synthetic images (NOT pytest-named, plain script)
```

## Global conventions (every module MUST follow)

- Images in memory: **BGR uint8 numpy arrays** (OpenCV convention), full resolution.
- All engine functions are pure: `(img, params) -> img` (new array; never mutate input).
- Internal float math: float32 in [0,1]. Convert at module boundaries only when needed.
- Luma/curve edits happen on L (or luma) only; chroma edits are explicit and bounded.
- Every auto function returns an **edit log dict** alongside the image so the UI can show what was done:
  `(out_img, log: dict)` where log values are JSON-serializable scalars.
- No prints in engine modules; use `logging.getLogger("leica")`.
- Type hints everywhere. No pytest files (`smoke.py` is a plain `python tests/smoke.py` script).
- Heavy imports (torch, mediapipe) are LAZY — inside functions / cached getters, so the server
  starts fast and modules degrade gracefully when a dep is missing.

## engine/io_utils.py

```python
def load_image(path: str | Path) -> np.ndarray            # BGR uint8; EXIF orientation APPLIED
def save_jpeg(img: np.ndarray, path: str | Path, src_path: str | Path | None = None,
              quality: int = 95) -> None                   # copy EXIF from src (piexif), strip
                                                           # Orientation tag (already applied)
def make_thumb(img: np.ndarray, max_side: int = 480) -> np.ndarray
def to_float(img: np.ndarray) -> np.ndarray                # uint8 BGR -> float32 [0,1]
def to_uint8(img: np.ndarray) -> np.ndarray                # clip + round
```

## engine/device.py

```python
def get_device() -> str        # "cuda" | "mps" | "cpu"; cached; MUST verify with a tiny
                               # tensor op (conv2d) on first call — on 1080 Ti an unsupported-arch
                               # wheel raises at kernel launch, then fall back to cpu.
def torch_available() -> bool  # importable AND functional
```

## engine/analysis.py

```python
@dataclass
class ImageStats:
    luma_p: dict[int, float]     # percentiles {1,5,25,50,75,95,99} of luma, float 0..1
    noise_sigma: float           # estimated noise std on [0,1] scale (see below)
    mean_sat: float              # mean HSV saturation 0..1
    is_lowkey: bool              # p50 < 0.30
    clipped_high: float          # fraction of pixels with luma > 0.98

def compute_stats(img: np.ndarray) -> ImageStats
def estimate_noise_sigma(img: np.ndarray) -> float
    # median absolute deviation of Laplacian on green channel, downscale-robust;
    # skimage.restoration.estimate_sigma acceptable. Return on [0,1] scale.
```

## engine/tone.py

```python
def auto_tone(img: np.ndarray, stats: ImageStats, strength: float = 1.0
              ) -> tuple[np.ndarray, dict]
```
Algorithm (single composed monotone 1D curve on L of Lab, built with PCHIP over control points):
- **Exposure**: gain so that luma p50 moves toward 0.42, bounded to [-1.2EV, +1.6EV] equivalent;
  reduce the target shift proportionally if `clipped_high > 0.01` (protect highlights).
- **Shadows**: if p5 < 0.06, lift shadows with a toe control point (max lift +0.06 at input 0.05).
- **Highlights**: if p99 > 0.97, soft-knee compress above 0.85 (roll-off, never hard clip).
- **Contrast**: gentle S-curve; slope from midtone spread (p75 − p25): if spread < 0.30 add
  contrast, if > 0.55 reduce. Pivot at p50.
- **Local contrast**: CLAHE on L (clipLimit=1.5, tile 8×8) blended at 25% × strength.
- **Vibrance**: saturation boost weighted toward low-sat pixels, max +12% × strength; pixels in
  the skin-hue range (Cr∈[135,175], Cb∈[80,125] in YCrCb approx) get ≤ 1/3 of the boost.
- `strength` scales every adjustment linearly. Log: `{"exposure_ev": ..., "shadow_lift": ...,
  "highlight_comp": ..., "contrast": ..., "vibrance": ...}`.

## engine/adjust.py — manual adjustments

```python
@dataclass
class AdjustParams:          # UI units [-100, 100] each; 0 disables a control
    exposure: float = 0.0    # +-2.0 EV (L*-domain gain + soft shoulder)
    contrast: float = 0.0    # power S-curve around fixed pivot 0.45
    highlights: float = 0.0  # bounded regional lift, white point pinned
    shadows: float = 0.0     # bounded regional lift, black point pinned
    whites: float = 0.0      # moves the white point (+-0.15)
    blacks: float = 0.0      # moves the black point (+-0.15)
    temp: float = 0.0        # R/B von Kries gains in linear light (+-0.25)
    tint: float = 0.0        # G gain in linear light (+-0.20); + is magenta
    vibrance: float = 0.0    # sat-weighted S change, skin-hue protected (1/3)
    saturation: float = 0.0  # uniform S multiplier (-100 = grayscale, +100 = x1.6)
    sharpen: float = 0.0     # [0,100] unsharp mask on L (100 -> +120% residual)
    grain: float = 0.0       # [0,100] gaussian film grain on L (fixed seed)
    vignette: float = 0.0    # +-100 -> corner L x (1 +- 0.35), smoothstep falloff

def params_from_dict(raw: dict) -> AdjustParams   # unknown keys ignored, values clamped

@dataclass
class GeomParams:            # geometry pass, applied BEFORE the color pipeline
    rot90: int = 0           # clockwise quarter turns 0..3
    angle: float = 0.0       # straighten [-15, 15] deg, + = clockwise
    crop: tuple | None = None  # normalized (x, y, w, h) on the rotated canvas

def geom_from_dict(raw: dict | None) -> GeomParams  # validated/clamped; full frame -> None
def geom_is_identity(g: GeomParams) -> bool
def inscribed_crop(w: int, h: int, angle_deg: float) -> tuple  # largest inner rect
def apply_geometry(img: np.ndarray, g: GeomParams) -> np.ndarray
def solve_wb_from_patch(bgr_patch: np.ndarray) -> tuple[float, float]  # WB eyedropper
def manual_adjust(img: np.ndarray, params: AdjustParams) -> tuple[np.ndarray, dict]
```
- Processing order mirrors the auto pipeline: temp/tint in LINEAR light (wb.py's
  de-gamma → gains → re-gamma), then ONE composed monotone curve on L of Lab
  (dense-grid composition → control points → PCHIP — same machinery as tone.py),
  then vibrance/saturation on HSV S with tone.py's skin-hue box. Manual edits
  must be image-independent (no stats).
- Curve stage order: shadows/highlights (unit-peak weights, peaks 0.25/0.75) →
  whites/blacks (endpoint weights, w(end)=1) → exposure gain + soft shoulder →
  contrast S-curve. Regional stages run FIRST on the identity ramp so exposure
  can never empty their regions (no slider goes dead), and each stage keeps
  |amplitude × max weight slope| < 1 so it is individually monotone — the whole
  composition is monotone by construction; the control-point maximum.accumulate
  is only a numerical safety net (a lost-monotonicity warning is logged).
- All-zero params is a STRICT no-op (returns a copy, identity log).
- Log: derived internal values `{"exposure_ev", "contrast", "highlights", "shadows",
  "whites", "blacks", "gain_r", "gain_g", "gain_b", "vibrance", "saturation"}`.

### Manual-adjust state (server-side, data/adjust/)

- `data/adjust/<id>_base.jpg` — byte-copy snapshot of the base (output if it exists,
  else the original) taken on FIRST preview/apply. Sliders are absolute values on
  this base, so re-adjusting replaces instead of compounding.
- `data/adjust/<id>_preview.jpg` — base downscaled to max side 1024 for live preview.
- `data/adjust/<id>.json` — last APPLIED state (restores the panel on reopen):
  `{"params": {...sliders}, "geom": {rot90, angle, crop} | null}` (legacy flat
  color-param files are still readable).
- `data/adjust/<id>_origprev.jpg` — 1024px preview of the ORIGINAL, for the
  geometry-aligned before side while a crop is pending.
- `data/adjust/<id>_origgeom.jpg` — full-res ORIGINAL with the saved geometry,
  cached (mtime-validated against the json): the lightbox before side must stay
  pixel-aligned with a cropped/rotated after side.
- `jobs.clear_adjust(id)` deletes all three after an enhance/preset job writes a new
  output for the image: auto edits reset manual edits (manual fine-tune is last).
  Preset jobs chain on `<id>_base.jpg` when it exists (the output is then a manual
  render — the manual look must not get baked into the preset run).
- Concurrency: `jobs.ADJUST_LOCK` serializes the state transitions — the worker's
  `write_output` + `clear_adjust` pair, the endpoints' base snapshot/read, and the
  apply's write + params persist (which re-checks the base still exists and answers
  409 if a job reset it mid-render). `io_utils.save_jpeg` writes atomically
  (unique tmp + replace) so concurrent readers never see a partial JPEG.

## engine/wb.py

```python
def auto_wb(img: np.ndarray, face_boxes: list[tuple[int,int,int,int]] | None = None,
            strength: float = 1.0) -> tuple[np.ndarray, dict]
```
- Estimate illuminant with **gray-edge** (Minkowski norm p=6 on gradients) → RGB gains.
- If faces given: compute mean skin chroma inside boxes (central 60% region), nudge gains so skin
  lands in the canonical skin locus in YCrCb (target Cr≈150, Cb≈105); blend 50/50 with gray-edge.
- Apply gains in linear light (sRGB de-gamma → gains → re-gamma). Cap gains to [0.7, 1.4].
- Log: `{"gain_r": ..., "gain_b": ..., "used_face": bool}`.

## engine/denoise.py

```python
def denoise(img: np.ndarray, sigma: float, strength: float = 1.0) -> tuple[np.ndarray, dict]
```
- If `sigma < 0.006` (clean image): return unchanged, log `{"applied": False}`.
- Neural path (if `device.torch_available()`): **SCUNet** `scunet_color_real_psnr`
  (weights via models/download.py). Tile 512 + overlap 64, feathered blend of overlaps, fp32.
  Model class: vendored minimal SCUNet definition in this file or `models/scunet_arch.py`
  (single-file, from cszn/SCUNet, MIT-ish license header kept).
- Classical fallback: `cv2.fastNlMeansDenoisingColored` with h ≈ sigma*255*0.9, hColor ≈ h*1.2.
- Final output = blend(original, denoised, min(1, sigma/0.02) * strength) — never over-smooth
  clean areas. Log: `{"applied": True, "method": "scunet"|"nlm", "sigma": ..., "blend": ...}`.

## engine/face.py

```python
@dataclass
class FaceInfo:
    box: tuple[int, int, int, int]      # x, y, w, h
    skin_mask: np.ndarray | None        # float32 HxW 0..1, feathered, None if landmarks failed

def detect_faces(img: np.ndarray) -> list[FaceInfo]
```
- Primary: **mediapipe FaceMesh** (refine_landmarks=False, static mode, max 8 faces).
  Skin mask = face-oval landmark polygon MINUS eyes/brows/lips polygons, then
  `cv2.GaussianBlur` feather (kernel ~ face_width/8) and multiplied by a YCrCb skin-color
  likelihood (Cr∈[133,180], Cb∈[77,127] soft range) to exclude hair/glasses.
- Fallback (mediapipe import/inference failure): OpenCV **YuNet** ONNX
  (`face_detection_yunet_2023mar.onnx` via models/download.py) for boxes; skin_mask from the
  YCrCb likelihood inside an inscribed ellipse of the box.
- Downscale image to max_side=1024 for detection; scale results back.

## engine/skin.py

```python
def smooth_skin(img: np.ndarray, faces: list[FaceInfo], strength: float = 0.5
                ) -> tuple[np.ndarray, dict]
def unify_skin_tone(img: np.ndarray, faces: list[FaceInfo], strength: float = 0.5
                    ) -> tuple[np.ndarray, dict]
```
- `smooth_skin` — frequency separation: low = `cv2.ximgproc.guidedFilter` if available else
  `cv2.bilateralFilter` (d ~ face_width/24 odd-clamped, sigmaColor 30, sigmaSpace 20);
  high = img − low. Output inside mask = low_smoothed + high × (1 − 0.45×strength)
  (keeps pore texture, evens tone; NEVER plastic blur). Blend by skin_mask × strength.
- `unify_skin_tone` — inside the union skin mask, shift each pixel's a/b (Lab) 30%×strength
  toward the robust (median) skin a/b; also compress a/b std by up to 20%×strength.
  Reduces blotchiness/redness without changing the overall look.
- Both no-op with empty faces. Log pixel-fraction affected + strength.

## engine/preset.py

A preset stores TARGET STATISTICS (not a fixed LUT) so each image is adaptively matched —
this is what makes a batch come out consistent.

```python
def fit_preset(ref_images: list[np.ndarray], name: str) -> dict          # JSON-serializable
def apply_preset(img: np.ndarray, preset: dict, strength: float = 1.0) -> np.ndarray
def save_preset(preset: dict, presets_dir: Path) -> str                  # returns preset id
def load_presets(presets_dir: Path) -> list[dict]
def delete_preset(preset_id: str, presets_dir: Path) -> None
```
Preset schema v1:
```json
{ "id": "uuid4hex", "name": "...", "version": 1, "created": "iso8601",
  "luma_curve": {"p": [1,5,25,50,75,95,99], "v": [...7 floats 0..1, averaged over refs]},
  "lab_ab":   {"a_mean": f, "a_std": f, "b_mean": f, "b_std": f},         // midtones only (0.15<L<0.85)
  "hue_sat":  {"bins": 12, "sat_mean": [...12], "count_w": [...12]},      // per-hue-bin mean saturation
  "grain": 0.0 }
```
Apply (all strength-blended, monotone-safe):
1. **Luma**: PCHIP map from the image's own luma percentiles → preset `luma_curve.v`
   (blend mapped curve with identity by `strength`; enforce monotonicity).
2. **Color cast**: shift midtone a/b means toward preset means (cap |Δ| ≤ 8 Lab units),
   scale a/b std toward preset std (ratio clamped to [0.6, 1.5]).
3. **Per-hue saturation**: multiply each hue bin's saturation toward preset bin mean
   (ratio clamped [0.5, 1.6], smooth-interpolated across bin edges, weighted by `count_w`
   so hues absent from refs are barely touched).
4. Skin-hue protection: pixels in skin range receive ≤ 50% of the chroma adjustments.

## engine/looks.py — built-in looks (film / photographer)

Fixed parametric recipes, unlike the adaptive statistics presets: each look is
a tone curve on L of Lab (PCHIP over hand-tuned control points), split-tone
Lab a/b casts (shadows/mids/highlights tents on the curved L), global +
per-hue-band saturation (7 band centers, smooth wrap interpolation, skin-hue
pixels get 1/3 of the change), optional B&W channel mix (Ansel = red-filter
mix that darkens skies), and grain/vignette reusing adjust.py's finishing
stage. `strength` crossfades the full recipe with the input.

```python
LOOKS: dict[str, dict]                     # registry: 5 films + 5 photographers
def list_looks() -> list[dict]             # preset-list entries, id "look_<key>", builtin: true
def is_look_id(preset_id: str) -> bool
def apply_look(img: np.ndarray, look_id: str, strength: float = 1.0
               ) -> tuple[np.ndarray, dict]
```

Wire-up: `GET /api/presets` prepends `list_looks()`; `POST /api/preset/apply`
routes `look_*` ids to a `{"kind": "look"}` pseudo-preset which
`jobs._run_preset` dispatches to `apply_look` (same chaining/reset semantics
as user presets). The UI shows looks under an **내장 필터** optgroup and hides
them from the preset manager (fixed recipes, not deletable).

## engine/frame.py — "Leica frame" export

Instagram-style Leica watermark frame: photo with a white border and a bottom info bar showing
camera model, shutter / aperture / ISO from EXIF, and the Leica red-dot badge.

```python
@dataclass
class ExifDisplay:
    camera: str          # "LEICA M11"  (EXIF Model, uppercased; fallback "LEICA")
    lens: str | None     # EXIF LensModel if present (M lenses often absent → None)
    focal: str | None    # "35mm"
    aperture: str | None # "f/1.4"
    shutter: str | None  # "1/250s" (or "0.5s" for slow)
    iso: str | None      # "ISO 400"
    dt: str | None       # "2026.07.10 18:42"

def read_exif_display(src_path: str | Path) -> ExifDisplay      # piexif/PIL; every field optional
def add_leica_frame(img: np.ndarray, exif: ExifDisplay) -> np.ndarray
```
Layout (Xiaomi/Leica-collab style, computed from image long side `S`):
- White margins: left/right/top = 2.5% of S; bottom bar = 8% of S (pure white #FFFFFF).
- Bottom bar, left block: camera model in bold dark text (~2.2% of S), lens (or empty) below
  in gray (~1.5% of S).
- Bottom bar, right block: **red dot badge** (filled circle, Leica red #E20612, diameter ~55% of
  bar height) with white italic "Leica" text centered; a thin vertical gray divider; then
  shooting params bold: `"{focal} {aperture} {shutter} {iso}"` (skip missing fields), and
  `dt` below in gray.
- Text via PIL ImageDraw. Font resolution helper: try, in order,
  Windows `C:/Windows/Fonts/segoeui.ttf` (+ `segoeuib.ttf`, `segoeuii.ttf` for bold/italic),
  macOS `/System/Library/Fonts/Helvetica.ttc`, else PIL default. Never crash on missing font.
- Missing EXIF entirely → still render frame with camera "LEICA" and no params line.

Server: `GET /api/image/{id}?v=framed` renders the frame over the OUTPUT if it exists else the
original, cached to `data/outputs/<id>_framed.jpg`; `GET /api/download?ids=...&frame=1` zips
framed versions. UI: **[라이카 액자]** checkbox next to the download button (affects download
and the lightbox preview toggle).

## engine/pipeline.py

```python
@dataclass
class EnhanceOptions:            # all fields optional with these defaults
    tone: float = 1.0            # 0 disables
    wb: float = 1.0
    denoise: float = 1.0
    skin_smooth: float = 0.5
    skin_tone: float = 0.5

def auto_enhance(img: np.ndarray, opts: EnhanceOptions) -> tuple[np.ndarray, dict]
    # order: stats → denoise(sigma) → faces → wb(faces) → tone → unify_skin_tone → smooth_skin
    # merged log: {"stats": {...}, "denoise": {...}, "wb": {...}, "tone": {...}, "skin": {...}}
def apply_preset_to_image(img: np.ndarray, preset: dict, strength: float) -> np.ndarray
```

## server/jobs.py

```python
@dataclass
class Job:
    id: str; kind: str                    # "enhance" | "preset"
    total: int; done: int; status: str    # "running" | "done" | "error"
    results: list[dict]                   # [{"id": image_id, "out_url": "/api/image/<id>?v=out", "log": {...}}]
    error: str | None

class JobStore:                           # thread-safe (threading.Lock)
    def create(self, kind: str, total: int) -> Job
    def get(self, job_id: str) -> Job | None
```
Batch processing runs in a `ThreadPoolExecutor(max_workers=1)` background (GPU serialization);
each finished image increments `done` so the UI can poll progress.

## server/main.py — REST API

| Method | Path | Body / Query | Returns |
|---|---|---|---|
| POST | `/api/upload` | multipart `files[]` | `[{id, name, w, h, thumb}]` (id = uuid4 hex; original saved to data/uploads; per-file failures are skipped and logged, 400 only if all fail) |
| GET  | `/api/images` | — | same list + `has_out` (whether an output exists, so the UI restores 완료 state after refresh) |
| POST | `/api/enhance` | `{ids: [...], options: {...EnhanceOptions}}` | `{job_id}` |
| POST | `/api/preset/create` | `{name, ref_ids: [...]}` | preset json (refs are previously uploaded ids) |
| GET  | `/api/presets` | — | built-in looks (`{id: "look_*", builtin: true}`) + user presets `[{id, name, created, thumb}]` |
| DELETE | `/api/preset/{id}` | — | `{ok: true}` |
| POST | `/api/preset/apply` | `{ids: [...], preset_id, strength}` | `{job_id}` — chains on the enhanced output when one exists (자동 보정 → 프리셋), else the original; `preset_id: "look_*"` applies a built-in look instead (404 if unknown) |
| GET  | `/api/adjust/{id}` | — | `{params: {...} \| null, geom: {...} \| null}` — last applied state |
| POST | `/api/adjust/preview` | `{id, params, geom, source}` | `image/jpeg` bytes — geometry + params rendered on the 1024px preview base (synchronous, for live sliders); `source: "orig"` renders the ORIGINAL preview with geometry only (before side while a crop is pending) |
| POST | `/api/adjust/apply` | `{id, params, geom}` | `{ok, out_url, log}` — full-res render of geometry+params on the base → outputs/<id>.jpg (thumb + framed cache refreshed), state persisted |
| POST | `/api/adjust/wb_sample` | `{id, x, y, geom}` | `{temp, tint}` — WB eyedropper: sliders that neutralize the clicked point (normalized coords on the geometry-applied preview) |
| POST | `/api/image/{id}/meta` | `{rating?, flag?, frame?}` | merged entry — rating 0..5, flag ""\|"pick"\|"reject" (invalid flags ignored), per-photo frame bool; persisted in data/meta.json |
| DELETE | `/api/image/{id}` | — | `{ok: true}` — removes upload + output + thumbs + frame cache + adjust state + index/meta entries |
| GET  | `/api/exif/{id}` | — | ExifDisplay dict (camera/lens/focal/aperture/shutter/iso/dt, all optional) |
| GET  | `/api/job/{job_id}` | — | Job as JSON |
| GET  | `/api/image/{id}` | `?v=orig\|out\|thumb\|out_thumb\|framed\|orig_geom` | image file (`orig_geom` = original with the saved geometry, cached) |
| GET  | `/api/download` | `?ids=a,b,c` | zip of outputs (fall back to original if no output); zip is built on disk, not in RAM |
| POST | `/api/download` | `{ids, frame}` or `{items: [{id, frame}], quality, max_side}` | same zip — POST body avoids the ~16 KB GET request-line limit; `items` gives per-photo frame choice, `quality`/`max_side` re-encode members (EXIF preserved) |
| GET  | `/` | — | web/index.html (StaticFiles mount for /static → web/) |

CORS not needed (same origin). Port **8791**. Errors → JSON `{detail}` with proper status codes.

## web/ — frontend (vanilla, no CDN, dark theme)

Single page, Korean UI labels:
- Header: brand, global frame default checkbox, **[다운로드]** (opens the export dialog).
- Toolbar: **[사진 추가]**, **[자동 보정]** + per-stage checkboxes (톤/WB/노이즈/피부) + its own
  강도 slider (options map 1:1 to `EnhanceOptions`; skin stages get strength × 0.5), preset
  dropdown + **[프리셋 적용]** + **[프리셋 관리]** + a separate preset 강도 slider.
- Selection bar: **[전체 선택]/[선택 해제]**, count, **[선택 삭제]**, **[보정 동기화]** (applies the
  copied adjust state to the selection via sequential `/api/adjust/apply`), flag filter
  (전체/픽만/제외 숨김/제외만) + min-rating filter. Batch actions target the selection when one
  exists, else everything passing the filter.
- Drag-and-drop anywhere → upload; grid of cards (thumb, filename, status badge:
  대기/처리중/완료, star/flag/frame sub-row, hover checkbox + delete). Click opens the lightbox;
  Ctrl+click toggles selection, Shift+click range-selects. Progress bar during jobs
  (poll `/api/job/` every 700 ms).
- Lightbox: **before/after slider** (two stacked `<img>`, clip-path on the top one; drag
  handle), EXIF line, prev/next, star + P/X buttons, WB 스포이드, 클리핑 overlay toggle,
  자르기 (crop mode), wheel zoom + drag pan (compare collapses to after-only while zoomed),
  double-click 100%, histogram canvas with clip indicators. Esc closes. Shows the edit log
  (small, collapsible).
- Keyboard: ←/→ nav · `\` hold shows the original · 0–5 rating · P/X/U flags · J clipping ·
  C crop · W eyedropper · Delete removes the photo · Ctrl+Z / Ctrl+Shift+Z (or Ctrl+Y)
  session undo/redo of the adjust state · Ctrl+A selects all (grid).
- Crop mode: aspect presets (자유/원본/1:1/3:2/2:3/4:5/16:9/9:16), ↺/↻ 90°, straighten slider
  ±15° with rule-of-thirds grid; the default box is the largest inscribed rect for the angle
  (JS mirror of `inscribed_crop`); [완료] stores the geometry into the adjust state — the
  full-res render still happens on [적용].
- Lightbox right side: **수동 보정 panel** — Light (노출/대비/하이라이트/섀도우/흰색 계열/검정 계열),
  Color (색온도/색조/생동감/채도) and Finish (샤픈/그레인/비네트) sliders. Slider input →
  debounced (150 ms) `POST /api/adjust/preview` → blob into the after image (stale responses
  dropped by sequence number). The before side follows the geometry (`orig_geom`, or a
  `source: "orig"` preview while a crop is pending). **[복사]/[붙여넣기]** move the whole state
  between photos; **[초기화]** zeroes everything; **[적용]** runs the full-res apply and updates
  the card/thumb. State restores from `GET /api/adjust/{id}` on reopen; a finished
  enhance/preset job resets the panel (server cleared the state).
- Export dialog: target (selection/all-filtered), quality, long-edge resize, frame mode
  (없음/전체 적용/사진별 설정 — per-photo flag from the lightbox 라이카 액자 checkbox, stored in meta).
- Preset manager modal: pick reference images (separate small uploader), name, [만들기];
  list existing presets with thumb + delete.
- Keep it minimal & clean: system font stack, ~14px base, accent #d0a24f (Leica-ish brass).

## models/download.py

```python
WEIGHTS = {
  "scunet_color_real_psnr.pth": "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
  "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
}
def ensure_weights(name: str) -> Path   # download to models/ if missing, verify size > 1MB, retries
```
Called lazily from denoise.py / face.py — server must start even offline (features degrade).

## requirements.txt

fastapi, uvicorn[standard], python-multipart, numpy, opencv-contrib-python, pillow, piexif,
scipy, scikit-image, mediapipe, requests. **torch installed separately** (platform-specific
index URL) — README documents: Windows/CUDA `pip install torch --index-url https://download.pytorch.org/whl/cu121`,
macOS plain `pip install torch`. Engine works without torch (classical denoise fallback).

## tests/smoke.py (plain script)

1. Generate synthetic images: (a) dark noisy image (gradient + gaussian noise σ=0.03),
   (b) normal bright image, (c) low-contrast flat image.
2. Run `compute_stats`, `auto_enhance` on each → assert output dtype/shape, p50 moved toward
   0.42 for (a), no NaN, log keys present.
3. Fit a preset from (b), apply to (a) at strength 1.0 and 0.0 → assert strength 0 ≈ identity
   (max diff ≤ 2), strength 1 changes the histogram toward the ref.
4. Round-trip a preset through save/load. Exit non-zero on any failure, print a result table.
5. manual_adjust: all-zero params is an exact no-op (and never mutates input); exposure ±
   moves p50 in the right direction; saturation −100 ≈ grayscale; temp +60 raises mean R and
   lowers mean B; extreme params stay finite; the composed LUT stays monotone at slider
   extremes with no endpoint crush (shadows −100 keeps blacks distinct, highlights +100
   keeps whites distinct) and whites/highlights stay live under negative exposure;
   log keys present + JSON-serializable.
6. geometry + finishing + eyedropper: identity geometry is an exact no-op; rot90 swaps dims
   and 4× rot90 round-trips; a fine angle auto-crops to the inscribed rect; crop rect dims
   match; geom_from_dict neutralizes garbage; sharpen raises Laplacian variance; grain raises
   the noise-sigma estimate; vignette −100 darkens corners but not the center;
   solve_wb_from_patch neutralizes a synthetic warm cast.
7. looks: registry has ≥10 entries incl. portra400 with valid `look_*` ids; every look
   renders finite uint8 at strength 1; strength 0 ≈ identity; Portra warms R−B; Tri-X is
   grayscale; the Ansel red-filter mix renders blue darker than green.
