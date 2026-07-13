# leica-lab

Personal AI photo retouching web app for Leica M JPGs. Local-only (FastAPI + vanilla JS, port 8791).

- **Auto enhance**: exposure / contrast / highlights / shadows / white balance / low-light denoise
  (SCUNet) / skin tone unification / skin smoothing — one click, batch. Preserves Leica color character.
- **Presets**: fit a reusable tone preset from reference photos, batch-apply with a strength slider.
- **Manual adjust**: Lightroom-style basic panel per photo — exposure / contrast / highlights /
  shadows / whites / blacks / temp / tint / vibrance / saturation sliders with live preview.
  Sliders are absolute on a snapshotted base (re-adjusting never compounds); an auto
  enhance/preset run resets manual edits.
- **Leica frame export**: white border + bottom bar with camera model, shutter / aperture / ISO
  from EXIF and the red-dot badge.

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
```

Open http://localhost:8791

## Layout

See [DESIGN.md](DESIGN.md) for the full module contract.
