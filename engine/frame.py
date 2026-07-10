"""Leica frame export: white border + bottom info bar with EXIF and red-dot badge.

Renders the Instagram-style "Leica watermark frame": the photo on a white canvas
with 2.5% margins, plus an 8% bottom bar showing camera model / lens on the left
and the red-dot badge, a divider, and shooting parameters on the right.

Conventions (see DESIGN.md):
- Images are BGR uint8 numpy arrays; functions are pure (input never mutated).
- Drawing happens in PIL RGB space; color constants below are RGB tuples.
- EXIF reading never raises: every field is optional and failures degrade to None.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("leica")

# --- Colors (RGB, PIL drawing space; module input/output arrays are BGR) ----
_LEICA_RED: tuple[int, int, int] = (226, 6, 18)  # #E20612
_TEXT_DARK: tuple[int, int, int] = (32, 32, 32)
_TEXT_GRAY: tuple[int, int, int] = (128, 128, 128)
_DIVIDER_GRAY: tuple[int, int, int] = (190, 190, 190)
_WHITE: tuple[int, int, int] = (255, 255, 255)

# Pillow >= 9.1 moved resampling filters to Image.Resampling; older keeps them flat.
_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

# --- EXIF tag ids (identical numeric ids in piexif and PIL) -----------------
_TAG_MODEL = 272            # 0th IFD
_TAG_EXPOSURE_TIME = 33434  # Exif IFD
_TAG_FNUMBER = 33437
_TAG_ISO = 34855            # ISOSpeedRatings
_TAG_DT_ORIGINAL = 36867    # DateTimeOriginal
_TAG_FOCAL = 37386          # FocalLength
_TAG_LENS_MODEL = 42036
_EXIF_IFD_POINTER = 0x8769

_Font = ImageFont.FreeTypeFont | ImageFont.ImageFont
# (text, font, RGB color, nominal line height in px)
_Line = tuple[str, _Font, tuple[int, int, int], int]


@dataclass
class ExifDisplay:
    camera: str           # "LEICA M11"  (EXIF Model, uppercased; fallback "LEICA")
    lens: str | None      # EXIF LensModel if present (M lenses often absent -> None)
    focal: str | None     # "35mm"
    aperture: str | None  # "f/1.4"
    shutter: str | None   # "1/250s" (or "0.5s" for slow)
    iso: str | None       # "ISO 400"
    dt: str | None        # "2026.07.10 18:42"


# ---------------------------------------------------------------------------
# EXIF reading / formatting
# ---------------------------------------------------------------------------

def _decode_str(v: object) -> str | None:
    """Decode an EXIF string value (bytes or str) to a stripped str, None if empty."""
    if v is None:
        return None
    try:
        s = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else str(v)
        s = s.strip().strip("\x00").strip()
        return s or None
    except Exception:
        return None


def _rat_to_float(v: object) -> float | None:
    """Convert an EXIF rational ((num, den) tuple, PIL IFDRational, or number) to float."""
    try:
        if isinstance(v, (tuple, list)):
            if len(v) != 2:
                return None
            num, den = float(v[0]), float(v[1])
            return num / den if den else None
        if hasattr(v, "numerator") and hasattr(v, "denominator"):
            den = float(v.denominator)
            return float(v.numerator) / den if den else None
        return float(v)  # type: ignore[arg-type]
    except Exception:
        return None


def _fmt_shutter(v: object) -> str | None:
    """(1, 250) -> '1/250s'; slow exposures render as decimal seconds: '0.5s', '2s'."""
    sec = _rat_to_float(v)
    if sec is None or sec <= 0.0:
        return None
    if sec >= 0.5:
        txt = f"{sec:.1f}".rstrip("0").rstrip(".")
        return f"{txt}s"
    return f"1/{int(round(1.0 / sec))}s"


def _fmt_aperture(v: object) -> str | None:
    """(14, 10) -> 'f/1.4'; integral values drop the decimal: 'f/2'."""
    f = _rat_to_float(v)
    if f is None or f <= 0.0:
        return None
    if abs(f - round(f)) < 0.05:
        return f"f/{int(round(f))}"
    return f"f/{f:.1f}"


def _fmt_focal(v: object) -> str | None:
    """(35, 1) -> '35mm'; non-integral keeps one decimal: '28.5mm'."""
    mm = _rat_to_float(v)
    if mm is None or mm <= 0.0:
        return None
    if abs(mm - round(mm)) < 0.05:
        return f"{int(round(mm))}mm"
    return f"{mm:.1f}mm"


def _fmt_iso(v: object) -> str | None:
    """int or tuple of ints -> 'ISO 400'."""
    try:
        if isinstance(v, (tuple, list)):
            v = v[0] if v else None
        if v is None:
            return None
        iso = int(v)
        return f"ISO {iso}" if iso > 0 else None
    except Exception:
        return None


def _fmt_datetime(v: object) -> str | None:
    """'2026:07:10 18:42:11' -> '2026.07.10 18:42'."""
    s = _decode_str(v)
    if not s:
        return None
    try:
        parts = s.split(" ", 1)
        date_part = parts[0].replace(":", ".").strip()
        if len(date_part) != 10:
            return None
        if len(parts) == 2:
            hhmm = parts[1].strip()[:5]
            if hhmm:
                return f"{date_part} {hhmm}"
        return date_part
    except Exception:
        return None


def _read_raw_tags(src_path: str | Path) -> tuple[dict, dict]:
    """Return (ifd0, exif_ifd) dicts keyed by numeric tag id; empty dicts on any failure.

    piexif is preferred (lazy import); PIL's getexif is the fallback so that
    a missing piexif or an unsupported container still degrades gracefully.
    """
    path = str(src_path)
    try:
        import piexif  # lazy: reading must work (as no-op) even if piexif is absent

        d = piexif.load(path)
        return dict(d.get("0th") or {}), dict(d.get("Exif") or {})
    except Exception as exc:
        logger.debug("piexif EXIF read failed for %s: %s", path, exc)
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            ifd0 = {int(k): val for k, val in exif.items()}
            exif_ifd = {int(k): val for k, val in exif.get_ifd(_EXIF_IFD_POINTER).items()}
            return ifd0, exif_ifd
    except Exception as exc:
        logger.debug("PIL EXIF read failed for %s: %s", path, exc)
    return {}, {}


def read_exif_display(src_path: str | Path) -> ExifDisplay:
    """Extract display-ready EXIF fields. Every field optional; never raises."""
    ifd0, exif_ifd = _read_raw_tags(src_path)
    camera = _decode_str(ifd0.get(_TAG_MODEL))
    return ExifDisplay(
        camera=camera.upper() if camera else "LEICA",
        lens=_decode_str(exif_ifd.get(_TAG_LENS_MODEL)),
        focal=_fmt_focal(exif_ifd.get(_TAG_FOCAL)),
        aperture=_fmt_aperture(exif_ifd.get(_TAG_FNUMBER)),
        shutter=_fmt_shutter(exif_ifd.get(_TAG_EXPOSURE_TIME)),
        iso=_fmt_iso(exif_ifd.get(_TAG_ISO)),
        dt=_fmt_datetime(exif_ifd.get(_TAG_DT_ORIGINAL)),
    )


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False, italic: bool = False) -> _Font:
    """Font resolution with graceful fallback: Segoe UI -> Helvetica -> PIL default."""
    if bold:
        primary = "C:/Windows/Fonts/segoeuib.ttf"
    elif italic:
        primary = "C:/Windows/Fonts/segoeuii.ttf"
    else:
        primary = "C:/Windows/Fonts/segoeui.ttf"
    candidates = (primary, "C:/Windows/Fonts/segoeui.ttf",
                  "/System/Library/Fonts/Helvetica.ttc")
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1 accepts size
    except Exception:
        return ImageFont.load_default()


def _red_dot_badge(diameter: int) -> Image.Image:
    """Render the red-dot 'Leica' badge, antialiased via 4x supersample + LANCZOS."""
    d = max(1, int(diameter))
    ss = 4
    big = d * ss
    im = Image.new("RGB", (big, big), _WHITE)
    dr = ImageDraw.Draw(im)
    dr.ellipse([0, 0, big - 1, big - 1], fill=_LEICA_RED)
    # Fit italic "Leica" to ~78% of the dot width (two-pass measure).
    size = max(6, round(big * 0.35))
    font = _load_font(size, italic=True)
    tw = dr.textlength("Leica", font=font)
    if tw > 0:
        size = max(6, round(size * (big * 0.78) / tw))
        font = _load_font(size, italic=True)
    bbox = dr.textbbox((0, 0), "Leica", font=font)
    tx = (big - (bbox[2] - bbox[0])) / 2.0 - bbox[0]
    ty = (big - (bbox[3] - bbox[1])) / 2.0 - bbox[1]
    dr.text((tx, ty), "Leica", font=font, fill=_WHITE)
    return im.resize((d, d), _LANCZOS)


def _draw_lines_left(draw: ImageDraw.ImageDraw, lines: list[_Line],
                     x: int, bar_top: int, bar_h: int, gap: int) -> None:
    """Draw left-aligned text lines vertically centered as a block in the bar."""
    if not lines:
        return
    total = sum(line[3] for line in lines) + gap * (len(lines) - 1)
    y = bar_top + max(0, (bar_h - total) // 2)
    for text, font, color, height in lines:
        draw.text((x, y), text, font=font, fill=color)
        y += height + gap


def _draw_lines_right(draw: ImageDraw.ImageDraw, lines: list[_Line],
                      right_x: int, bar_top: int, bar_h: int, gap: int) -> int:
    """Draw right-aligned text lines centered in the bar; return block width in px."""
    if not lines:
        return 0
    widths = [int(round(draw.textlength(line[0], font=line[1]))) for line in lines]
    block_w = max(widths)
    total = sum(line[3] for line in lines) + gap * (len(lines) - 1)
    y = bar_top + max(0, (bar_h - total) // 2)
    for (text, font, color, height), tw in zip(lines, widths):
        draw.text((right_x - tw, y), text, font=font, fill=color)
        y += height + gap
    return block_w


def add_leica_frame(img: np.ndarray, exif: ExifDisplay) -> np.ndarray:
    """Return a new BGR uint8 image: white margins + bottom info bar + red-dot badge.

    Layout (from image long side S): left/right/top margins 2.5% of S, bottom bar
    8% of S. Left block: camera (bold dark) over lens (gray). Right block, right-
    aligned to the photo edge: red dot, thin gray divider, params (bold) over dt.
    """
    h, w = img.shape[:2]
    s = max(h, w)
    margin = max(4, round(0.025 * s))
    bar_h = max(16, round(0.08 * s))

    canvas = np.full((margin + h + bar_h, w + 2 * margin, 3), 255, dtype=np.uint8)
    canvas[margin:margin + h, margin:margin + w] = img

    pil = Image.fromarray(canvas[:, :, ::-1])  # BGR -> RGB for PIL drawing
    draw = ImageDraw.Draw(pil)

    bar_top = margin + h
    right_x = margin + w

    cam_size = max(10, round(0.022 * s))
    sub_size = max(8, round(0.015 * s))
    line_gap = max(2, round(cam_size * 0.35))
    f_bold = _load_font(cam_size, bold=True)
    f_sub = _load_font(sub_size)

    # Left block: camera model + lens (if any).
    left_lines: list[_Line] = [(exif.camera, f_bold, _TEXT_DARK, cam_size)]
    if exif.lens:
        left_lines.append((exif.lens, f_sub, _TEXT_GRAY, sub_size))
    _draw_lines_left(draw, left_lines, margin, bar_top, bar_h, line_gap)

    # Right block: "{focal} {aperture} {shutter} {iso}" (missing fields skipped) + dt.
    params = " ".join(p for p in (exif.focal, exif.aperture, exif.shutter, exif.iso) if p)
    right_lines: list[_Line] = []
    if params:
        right_lines.append((params, f_bold, _TEXT_DARK, cam_size))
    if exif.dt:
        right_lines.append((exif.dt, f_sub, _TEXT_GRAY, sub_size))
    block_w = _draw_lines_right(draw, right_lines, right_x, bar_top, bar_h, line_gap)

    gap = max(3, round(bar_h * 0.25))
    dot_d = max(8, round(bar_h * 0.55))
    if right_lines:
        # Thin vertical gray divider between the badge and the params block.
        div_w = max(1, round(s * 0.0015))
        div_h = max(4, round(bar_h * 0.55))
        div_x1 = right_x - block_w - gap
        div_x0 = div_x1 - div_w
        div_y0 = bar_top + (bar_h - div_h) // 2
        draw.rectangle([div_x0, div_y0, div_x1, div_y0 + div_h], fill=_DIVIDER_GRAY)
        dot_x = div_x0 - gap - dot_d
    else:
        dot_x = right_x - dot_d
    dot_y = bar_top + (bar_h - dot_d) // 2
    pil.paste(_red_dot_badge(dot_d), (max(0, dot_x), dot_y))

    return np.ascontiguousarray(np.array(pil)[:, :, ::-1])  # RGB -> BGR
