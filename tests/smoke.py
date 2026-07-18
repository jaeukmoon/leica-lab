"""End-to-end smoke test for the leica-lab engine on synthetic images.

Plain script (NOT pytest): run as `python tests/smoke.py` from anywhere.
Covers the DESIGN.md test plan:
  1. synthetic images: dark+noisy, normal bright, low-contrast flat
  2. compute_stats + auto_enhance on each (dtype/shape, p50 toward 0.42,
     no NaN, log keys present)
  3. preset fit from the bright image, apply at strength 0.0 / 1.0
  4. preset save/load round trip

It must run without torch/mediapipe and must never download model weights:
white balance and skin stages are disabled (their face-detection prerequisite
would fetch YuNet weights), and denoise runs only when torch is absent (the
classical NLM fallback needs no weights; the neural path would fetch SCUNet
weights). Exits non-zero on any failure and prints a pass/fail table.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from engine.adjust import (
    AdjustParams,
    GeomParams,
    apply_geometry,
    geom_from_dict,
    geom_is_identity,
    inscribed_crop,
    manual_adjust,
    params_from_dict,
    solve_wb_from_patch,
)
from engine.analysis import ImageStats, compute_stats
from engine.looks import LOOKS, apply_look, is_look_id, list_looks
from engine.device import torch_available
from engine.pipeline import EnhanceOptions, auto_enhance
from engine.preset import apply_preset, fit_preset, load_presets, save_preset

H, W = 256, 384
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
LOG_KEYS = ("stats", "denoise", "wb", "tone", "skin")
TONE_LOG_KEYS = ("exposure_ev", "shadow_lift", "highlight_comp", "contrast", "vibrance")
ADJUST_LOG_KEYS = (
    "exposure_ev", "contrast", "highlights", "shadows", "whites", "blacks",
    "gain_r", "gain_g", "gain_b", "vibrance", "saturation",
    "sharpen", "grain", "vignette",
)


# ---------------------------------------------------------------------------
# synthetic images (BGR uint8)
# ---------------------------------------------------------------------------

def _to_uint8(img01: np.ndarray) -> np.ndarray:
    return np.clip(img01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def make_dark_noisy() -> np.ndarray:
    """(a) dark gradient + gaussian noise sigma=0.03."""
    rng = np.random.default_rng(7)
    ramp = np.linspace(0.06, 0.30, W, dtype=np.float32)
    base = np.tile(ramp, (H, 1))
    img = np.stack([base, base, base], axis=-1)
    img = img + rng.normal(0.0, 0.03, size=img.shape).astype(np.float32)
    return _to_uint8(img)


def make_bright() -> np.ndarray:
    """(b) normal-exposure colorful image (smooth gradients, no noise)."""
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    b = 0.35 + 0.30 * xx
    g = 0.45 + 0.25 * yy
    r = 0.55 + 0.25 * (1.0 - xx)
    return _to_uint8(np.stack([b, g, r], axis=-1).astype(np.float32))


def make_flat() -> np.ndarray:
    """(c) low-contrast flat mid-gray image."""
    ramp = np.linspace(0.42, 0.50, W, dtype=np.float32)
    base = np.tile(ramp, (H, 1))
    return _to_uint8(np.stack([base, base, base], axis=-1))


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------

def run_steps(
    steps: list[tuple[str, Callable[[], None]]]
) -> list[tuple[str, bool, str]]:
    """Run every step; any exception (assert or crash) marks it FAIL."""
    results: list[tuple[str, bool, str]] = []
    for name, fn in steps:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a smoke step must never abort the run
            results.append((name, False, f"{type(exc).__name__}: {exc}"))
        else:
            results.append((name, True, ""))
    return results


def main() -> int:
    imgs: dict[str, np.ndarray] = {
        "dark": make_dark_noisy(),
        "bright": make_bright(),
        "flat": make_flat(),
    }
    stats: dict[str, ImageStats] = {}
    enhanced: dict[str, np.ndarray] = {}
    logs: dict[str, dict] = {}
    preset_ctx: dict[str, dict] = {}

    # wb/skin off: their face-detection prerequisite may download YuNet weights.
    # denoise off when torch is functional: the neural path downloads SCUNet
    # weights; without torch the classical NLM fallback (no weights) is tested.
    opts = EnhanceOptions(
        tone=1.0,
        wb=0.0,
        denoise=0.0 if torch_available() else 1.0,
        skin_smooth=0.0,
        skin_tone=0.0,
    )

    def check_stats(name: str) -> None:
        s = compute_stats(imgs[name])
        stats[name] = s
        for p in PERCENTILES:
            v = s.luma_p[p]
            assert 0.0 <= v <= 1.0, f"luma_p[{p}]={v} out of [0,1]"
        assert 0.0 <= s.clipped_high <= 1.0, f"clipped_high={s.clipped_high}"
        assert 0.0 <= s.mean_sat <= 1.0, f"mean_sat={s.mean_sat}"
        assert s.noise_sigma >= 0.0, f"noise_sigma={s.noise_sigma}"

    def stats_dark_extra() -> None:
        s = stats["dark"]
        assert s.is_lowkey, f"dark image should be lowkey (p50={s.luma_p[50]:.3f})"
        assert s.noise_sigma > 0.006, (
            f"noise_sigma={s.noise_sigma:.4f} should exceed 0.006 (sigma=0.03 injected)"
        )

    def stats_bright_extra() -> None:
        s = stats["bright"]
        assert not s.is_lowkey, f"bright image flagged lowkey (p50={s.luma_p[50]:.3f})"
        assert s.noise_sigma < stats["dark"].noise_sigma, (
            f"clean image noisier than noisy one: {s.noise_sigma:.4f}"
        )

    def enhance(name: str) -> None:
        src = imgs[name]
        before = src.copy()
        out, log = auto_enhance(src, opts)
        enhanced[name] = out
        logs[name] = log
        assert out.dtype == np.uint8, f"dtype={out.dtype}"
        assert out.shape == src.shape, f"shape={out.shape} != {src.shape}"
        assert np.isfinite(out.astype(np.float32)).all(), "NaN/inf in output"
        assert np.array_equal(src, before), "auto_enhance mutated its input"
        for key in LOG_KEYS:
            assert key in log, f"log missing key {key!r}: {sorted(log)}"
        json.dumps(log)  # merged edit log must be JSON-serializable

    def enhance_dark_p50() -> None:
        p50_in = stats["dark"].luma_p[50]
        p50_out = compute_stats(enhanced["dark"]).luma_p[50]
        assert abs(p50_out - 0.42) < abs(p50_in - 0.42), (
            f"p50 did not move toward 0.42: {p50_in:.3f} -> {p50_out:.3f}"
        )

    def tone_log_keys() -> None:
        tone_log = logs["dark"]["tone"]
        for key in TONE_LOG_KEYS:
            assert key in tone_log, f"tone log missing {key!r}: {sorted(tone_log)}"

    def preset_fit() -> None:
        preset = fit_preset([imgs["bright"]], "smoke-ref")
        preset_ctx["preset"] = preset
        assert preset["version"] == 1, f"version={preset['version']}"
        assert preset["name"] == "smoke-ref"
        assert len(preset["luma_curve"]["p"]) == 7
        assert len(preset["luma_curve"]["v"]) == 7
        for key in ("a_mean", "a_std", "b_mean", "b_std"):
            assert key in preset["lab_ab"], f"lab_ab missing {key!r}"
        hs = preset["hue_sat"]
        assert hs["bins"] == len(hs["sat_mean"]) == len(hs["count_w"]), "hue_sat size mismatch"
        json.dumps(preset)  # preset must be JSON-serializable

    def preset_strength0() -> None:
        out = apply_preset(imgs["dark"], preset_ctx["preset"], strength=0.0)
        diff = int(np.abs(out.astype(np.int16) - imgs["dark"].astype(np.int16)).max())
        assert diff <= 2, f"strength 0 is not identity: max diff {diff}"

    def preset_strength1() -> None:
        out = apply_preset(imgs["dark"], preset_ctx["preset"], strength=1.0)
        assert out.dtype == np.uint8 and out.shape == imgs["dark"].shape
        ref_p50 = stats["bright"].luma_p[50]
        before = stats["dark"].luma_p[50]
        after = compute_stats(out).luma_p[50]
        assert abs(after - ref_p50) < abs(before - ref_p50), (
            f"histogram not pulled toward ref: p50 {before:.3f} -> {after:.3f} "
            f"(ref {ref_p50:.3f})"
        )

    def preset_roundtrip() -> None:
        preset = preset_ctx["preset"]
        with tempfile.TemporaryDirectory() as tmp:
            pid = save_preset(preset, Path(tmp))
            assert pid == preset["id"], f"save_preset returned {pid!r}"
            loaded = load_presets(Path(tmp))
            assert len(loaded) == 1, f"expected 1 preset, got {len(loaded)}"
            assert loaded[0] == preset, "preset changed across save/load round trip"

    def luma_p50(img: np.ndarray) -> float:
        return compute_stats(img).luma_p[50]

    def adjust_identity() -> None:
        src = imgs["bright"]
        before = src.copy()
        out, log = manual_adjust(src, AdjustParams())
        assert np.array_equal(out, src), "all-zero params is not an exact no-op"
        assert out is not src, "no-op must still return a new array"
        assert np.array_equal(src, before), "manual_adjust mutated its input"
        for key in ADJUST_LOG_KEYS:
            assert key in log, f"adjust log missing {key!r}: {sorted(log)}"
        json.dumps(log)

    def adjust_exposure() -> None:
        p50 = luma_p50(imgs["dark"])
        up, _ = manual_adjust(imgs["dark"], AdjustParams(exposure=50))
        down, _ = manual_adjust(imgs["dark"], AdjustParams(exposure=-50))
        assert luma_p50(up) > p50, "exposure +50 did not brighten"
        assert luma_p50(down) < p50, "exposure -50 did not darken"

    def adjust_saturation() -> None:
        out, _ = manual_adjust(imgs["bright"], AdjustParams(saturation=-100))
        sat = compute_stats(out).mean_sat
        assert sat < 0.02, f"saturation -100 not grayscale (mean_sat={sat:.4f})"
        boosted, _ = manual_adjust(imgs["bright"], AdjustParams(saturation=60))
        assert compute_stats(boosted).mean_sat > compute_stats(imgs["bright"]).mean_sat, (
            "saturation +60 did not increase mean saturation"
        )

    def adjust_temp() -> None:
        out, _ = manual_adjust(imgs["bright"], AdjustParams(temp=60))
        src = imgs["bright"].astype(np.float64)
        dst = out.astype(np.float64)
        assert dst[:, :, 2].mean() > src[:, :, 2].mean(), "temp +60 did not raise R"
        assert dst[:, :, 0].mean() < src[:, :, 0].mean(), "temp +60 did not lower B"

    def adjust_extreme() -> None:
        params = params_from_dict({
            "exposure": 100, "contrast": -100, "highlights": 100, "shadows": -100,
            "whites": -100, "blacks": 100, "temp": -100, "tint": 100,
            "vibrance": 100, "saturation": 100, "bogus": 999, "tone": "x",
        })
        out, log = manual_adjust(imgs["dark"], params)
        assert out.dtype == np.uint8 and out.shape == imgs["dark"].shape
        assert np.isfinite(out.astype(np.float32)).all(), "NaN/inf in output"
        json.dumps(log)

    def adjust_monotone_lut() -> None:
        from engine.adjust import _build_curve
        cases = (
            {"shadows": -100}, {"shadows": 100}, {"highlights": 100}, {"highlights": -100},
            {"exposure": -100, "whites": 100}, {"exposure": 100, "contrast": -100,
             "highlights": 100, "shadows": -100, "whites": -100, "blacks": 100},
        )
        for kwargs in cases:
            lut_x, lut_y, _ = _build_curve(params_from_dict(kwargs))
            assert np.all(np.diff(lut_y) >= -1e-9), f"curve not monotone for {kwargs}"

    def adjust_no_endpoint_crush() -> None:
        from engine.adjust import _build_curve
        lut_x, lut_y, _ = _build_curve(params_from_dict({"shadows": -100}))
        assert np.all(lut_y[lut_x >= 0.05] > 0.0), "shadows -100 crushed blacks to 0"
        lut_x, lut_y, _ = _build_curve(params_from_dict({"highlights": 100}))
        assert np.all(lut_y[lut_x <= 0.95] < 1.0), "highlights +100 blew whites to 1"

    def adjust_live_under_neg_exposure() -> None:
        base, _ = manual_adjust(imgs["bright"], params_from_dict({"exposure": -60}))
        for key in ("whites", "highlights"):
            out, _ = manual_adjust(imgs["bright"],
                                   params_from_dict({"exposure": -60, key: 100}))
            assert not np.array_equal(base, out), f"{key} dead under negative exposure"

    def geom_identity() -> None:
        src = imgs["bright"]
        before = src.copy()
        out = apply_geometry(src, GeomParams())
        assert np.array_equal(out, src), "identity geometry changed pixels"
        assert out is not src, "identity geometry must still return a new array"
        assert np.array_equal(src, before), "apply_geometry mutated its input"
        assert geom_is_identity(geom_from_dict({})), "empty dict is not identity"

    def geom_rot90() -> None:
        src = imgs["bright"]
        r1 = apply_geometry(src, GeomParams(rot90=1))
        assert r1.shape == (W, H, 3), f"rot90=1 shape {r1.shape}"
        r2 = apply_geometry(src, GeomParams(rot90=2))
        assert r2.shape == src.shape, f"rot90=2 shape {r2.shape}"
        four = src
        for _ in range(4):
            four = apply_geometry(four, GeomParams(rot90=1))
        assert np.array_equal(four, src), "4x rot90 is not the identity"

    def geom_straighten() -> None:
        src = imgs["bright"]
        out = apply_geometry(src, GeomParams(angle=5.0))
        assert out.shape[0] < H and out.shape[1] < W, (
            f"straighten did not auto-crop: {out.shape}"
        )
        box = inscribed_crop(W, H, 5.0)
        assert 0.0 <= box[0] and box[0] + box[2] <= 1.0001, f"inscribed x range {box}"
        assert 0.0 <= box[1] and box[1] + box[3] <= 1.0001, f"inscribed y range {box}"
        assert box[2] < 1.0 and box[3] < 1.0, f"inscribed rect not shrunk {box}"

    def geom_crop_rect() -> None:
        src = imgs["bright"]
        out = apply_geometry(src, geom_from_dict({"crop": [0.25, 0.25, 0.5, 0.5]}))
        assert abs(out.shape[1] - W // 2) <= 1, f"crop width {out.shape[1]}"
        assert abs(out.shape[0] - H // 2) <= 1, f"crop height {out.shape[0]}"

    def geom_from_dict_garbage() -> None:
        g = geom_from_dict({"rot90": "x", "angle": float("nan"), "crop": [2, -1, 9, "y"]})
        assert g.rot90 == 0 and g.angle == 0.0, f"garbage not neutralized: {g}"
        g = geom_from_dict({"rot90": 7, "angle": 999, "crop": [0.0, 0.0, 1.0, 1.0]})
        assert g.rot90 == 3, f"rot90 not wrapped: {g.rot90}"
        assert g.angle == 15.0, f"angle not clamped: {g.angle}"
        assert g.crop is None, f"full-frame crop should collapse to None: {g.crop}"

    def finish_sharpen() -> None:
        import cv2
        def acutance(img: np.ndarray) -> float:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return float(cv2.Laplacian(gray, cv2.CV_64F).var())
        out, _ = manual_adjust(imgs["dark"], AdjustParams(sharpen=80))
        assert acutance(out) > acutance(imgs["dark"]) * 1.2, (
            "sharpen 80 did not raise Laplacian variance by 20%"
        )

    def finish_grain() -> None:
        before = compute_stats(imgs["flat"]).noise_sigma
        out, _ = manual_adjust(imgs["flat"], AdjustParams(grain=60))
        after = compute_stats(out).noise_sigma
        assert after > before + 0.005, f"grain 60 sigma {before:.4f} -> {after:.4f}"

    def finish_vignette() -> None:
        out, _ = manual_adjust(imgs["flat"], AdjustParams(vignette=-100))
        src = imgs["flat"].astype(np.float64)
        dst = out.astype(np.float64)
        corner_drop = src[:20, :20].mean() - dst[:20, :20].mean()
        cy, cx = H // 2, W // 2
        center_drop = abs(src[cy - 10:cy + 10, cx - 10:cx + 10].mean()
                          - dst[cy - 10:cy + 10, cx - 10:cx + 10].mean())
        assert corner_drop > 20.0, f"vignette -100 corner drop {corner_drop:.1f}"
        assert center_drop < 6.0, f"vignette -100 moved the center by {center_drop:.1f}"

    def wb_solve_neutralizes() -> None:
        gray = _to_uint8(np.full((64, 64, 3), 0.45, dtype=np.float32))
        cast, _ = manual_adjust(gray, AdjustParams(temp=40, tint=-30))
        temp, tint = solve_wb_from_patch(cast)
        assert temp < -15, f"solved temp {temp} should counter a warm cast"
        fixed, _ = manual_adjust(cast, AdjustParams(temp=temp, tint=tint))
        means = fixed.reshape(-1, 3).mean(axis=0)
        spread = float(means.max() - means.min())
        cast_means = cast.reshape(-1, 3).mean(axis=0)
        cast_spread = float(cast_means.max() - cast_means.min())
        assert spread < cast_spread * 0.35 and spread < 6.0, (
            f"solve did not neutralize: spread {cast_spread:.1f} -> {spread:.1f}"
        )

    def looks_registry() -> None:
        assert "portra400" in LOOKS, "portra400 missing"
        assert len(LOOKS) >= 10, f"expected >=10 looks, got {len(LOOKS)}"
        entries = list_looks()
        assert all(e["builtin"] and e["id"].startswith("look_") for e in entries)
        assert is_look_id("look_portra400") and not is_look_id("look_nope")
        json.dumps(entries)

    def looks_all_finite() -> None:
        src = imgs["bright"]
        for key in LOOKS:
            out, log = apply_look(src, key, 1.0)
            assert out.dtype == np.uint8 and out.shape == src.shape, key
            assert np.isfinite(out.astype(np.float32)).all(), f"NaN/inf in {key}"
            json.dumps(log)

    def looks_strength0() -> None:
        out, _ = apply_look(imgs["bright"], "look_portra400", 0.0)
        diff = int(np.abs(out.astype(np.int16) - imgs["bright"].astype(np.int16)).max())
        assert diff <= 2, f"strength 0 is not identity: max diff {diff}"

    def looks_portra_warms() -> None:
        out, _ = apply_look(imgs["bright"], "look_portra400", 1.0)
        src = imgs["bright"].astype(np.float64)
        dst = out.astype(np.float64)
        gap_src = src[:, :, 2].mean() - src[:, :, 0].mean()   # R - B
        gap_dst = dst[:, :, 2].mean() - dst[:, :, 0].mean()
        assert gap_dst > gap_src, f"portra did not warm: R-B {gap_src:.2f} -> {gap_dst:.2f}"

    def looks_bw_and_red_filter() -> None:
        out, _ = apply_look(imgs["bright"], "look_trix400", 1.0)
        sat = compute_stats(out).mean_sat
        assert sat < 0.03, f"tri-x not grayscale (mean_sat={sat:.4f})"
        # Ansel's red-filter mix must render blue darker than green.
        half = np.zeros((64, 128, 3), dtype=np.uint8)
        half[:, :64, 1] = 200   # left: green
        half[:, 64:, 0] = 200   # right: blue
        ansel, _ = apply_look(half, "look_anseladams", 1.0)
        g_luma = float(ansel[:, :64].mean())
        b_luma = float(ansel[:, 64:].mean())
        assert b_luma < g_luma, f"red filter: blue {b_luma:.1f} !< green {g_luma:.1f}"

    steps: list[tuple[str, Callable[[], None]]] = [
        ("stats: dark noisy", lambda: check_stats("dark")),
        ("stats: bright", lambda: check_stats("bright")),
        ("stats: flat", lambda: check_stats("flat")),
        ("stats: dark is lowkey + noisy", stats_dark_extra),
        ("stats: bright is clean", stats_bright_extra),
        ("enhance: dark noisy", lambda: enhance("dark")),
        ("enhance: bright", lambda: enhance("bright")),
        ("enhance: flat", lambda: enhance("flat")),
        ("enhance: dark p50 toward 0.42", enhance_dark_p50),
        ("enhance: tone log keys", tone_log_keys),
        ("preset: fit from bright", preset_fit),
        ("preset: strength 0 == identity", preset_strength0),
        ("preset: strength 1 toward ref", preset_strength1),
        ("preset: save/load round trip", preset_roundtrip),
        ("adjust: all-zero == exact no-op", adjust_identity),
        ("adjust: exposure moves p50", adjust_exposure),
        ("adjust: saturation -100 == grayscale", adjust_saturation),
        ("adjust: temp +60 warms", adjust_temp),
        ("adjust: extreme params stay finite", adjust_extreme),
        ("adjust: LUT monotone at slider extremes", adjust_monotone_lut),
        ("adjust: no black/white endpoint crush", adjust_no_endpoint_crush),
        ("adjust: whites/highlights live at low EV", adjust_live_under_neg_exposure),
        ("geom: identity == exact no-op", geom_identity),
        ("geom: rot90 shapes + 4x round trip", geom_rot90),
        ("geom: straighten auto-crops inscribed", geom_straighten),
        ("geom: crop rect dims", geom_crop_rect),
        ("geom: from_dict clamps garbage", geom_from_dict_garbage),
        ("finish: sharpen raises acutance", finish_sharpen),
        ("finish: grain raises noise sigma", finish_grain),
        ("finish: vignette darkens corners only", finish_vignette),
        ("wb: eyedrop solve neutralizes a cast", wb_solve_neutralizes),
        ("looks: registry + ids", looks_registry),
        ("looks: all 10 render finite", looks_all_finite),
        ("looks: strength 0 == identity", looks_strength0),
        ("looks: portra 400 warms R-B", looks_portra_warms),
        ("looks: tri-x grayscale + ansel red filter", looks_bw_and_red_filter),
    ]

    results = run_steps(steps)

    name_w = max(len(name) for name, _, _ in results)
    rule = "-" * (name_w + 8)
    print(rule)
    print(f"{'result':<6}  test")
    print(rule)
    n_failed = 0
    for name, ok, detail in results:
        mark = "PASS" if ok else "FAIL"
        line = f"{mark:<6}  {name}"
        if detail:
            line += f"  -- {detail}"
        print(line)
        n_failed += 0 if ok else 1
    print(rule)
    print(f"{len(results) - n_failed}/{len(results)} passed")
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
