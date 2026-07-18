# leica-lab

Personal AI photo retouching web app for Leica M JPGs. Local-only (FastAPI + vanilla JS, port 8791).

- **Auto enhance**: exposure / contrast / highlights / shadows / white balance / low-light denoise
  (SCUNet) / skin tone unification / skin smoothing — one click, batch. Preserves Leica color character.
- **Presets**: fit a reusable tone preset from reference photos, batch-apply with a strength slider.
- **Built-in looks**: film stocks (Portra 400, Kodak Gold 200, Fuji Pro 400H, CineStill 800T,
  Tri-X 400) and photographer styles (Cartier-Bresson, Ansel Adams, Moriyama, Saul Leiter,
  Eggleston) in the preset dropdown, with the same strength slider and 자동 보정 → 필터 chaining.
- **Manual adjust**: Lightroom-style basic panel per photo — exposure / contrast / highlights /
  shadows / whites / blacks / temp / tint / vibrance / saturation + finishing (sharpen / grain /
  vignette) sliders with live preview, WB eyedropper, and crop / 90° rotate / straighten.
  Sliders are absolute on a snapshotted base (re-adjusting never compounds); an auto
  enhance/preset run resets manual edits.
- **Editing workflow**: selection (checkbox / Shift / Ctrl) so batch actions can target a subset,
  star ratings + pick/reject culling with filters, per-photo delete, keyboard-driven lightbox
  (←/→, `\` compare, 0–5, P/X, J clipping, C crop, zoom+pan), histogram, settings copy-paste +
  batch sync, per-stage auto-enhance toggles.
- **Leica frame export**: white border + bottom bar with camera model, shutter / aperture / ISO
  from EXIF and the red-dot badge. Export dialog: quality, long-edge resize, per-photo frame.

## Setup

```bash
pip install -r requirements.txt

# torch (neural denoise) — optional but recommended:
#   Windows + NVIDIA:
pip install torch --index-url https://download.pytorch.org/whl/cu121
#   macOS (M-series):
pip install torch
```

Model weights (SCUNet, YuNet) download automatically on first use into `models/`.

## Run

```
run.bat        # Windows
./run.sh       # macOS/Linux
run.bat lan    # expose on the local network (phone/tablet), same for ./run.sh lan
```

Open http://localhost:8791

## Layout

See [DESIGN.md](DESIGN.md) for the full module contract.
