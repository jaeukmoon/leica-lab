# leica-lab — Feature Gap Analysis for a Comfortable Editing Workflow

**Date**: 2026-07-18
**Type**: architecture
**Status**: ❌ open (proposal — nothing implemented yet)

## Executive Summary
- Current app (origin/master `992be32`) covers **global color/tone** well: auto enhance, statistics presets, LR-style 10-slider manual panel, Leica frame export. But it has **no geometry tools (crop/rotate/straighten), no selection model (every action hits ALL photos), no keyboard navigation/zoom, and no way to delete a photo** — these four dominate day-to-day editing comfort.
- Immediate action: the Windows checkout is at `43fa3ad`, **2 commits behind** — the manual adjust panel exists only on origin. `git pull` before anything else.
- Proposed priorities: P1 = crop/rotate/straighten, photo selection + delete, lightbox keyboard nav + 100% zoom. P2 = histogram/clipping, settings copy-paste across photos, enhance stage toggles, export options. P3 = rating/culling, tone curve/HSL, sharpen/grain/vignette, RAW (existing phase 2).

## Details

### Current feature inventory (verified against origin/master `992be32`)
| Area | Present | Evidence |
|---|---|---|
| Upload | drag-drop batch, JPG/PNG | `web/index.html`, `POST /api/upload` |
| Auto enhance | tone/WB/SCUNet denoise/skin, one click, batch | `engine/pipeline.py` |
| Presets | fit from reference photos, adaptive stats transfer, strength, chains on enhanced output | `engine/preset.py` |
| Manual adjust | LR Basic 10 sliders, 150 ms live preview (1024 px), full-res apply, absolute-on-snapshot semantics | `engine/adjust.py` (origin only) |
| Compare | draggable before/after slider in lightbox, edit log | `web/app.js` |
| Export | zip download, Leica frame (EXIF info bar + red dot) | `engine/frame.py`, `/api/download` |

### Confirmed absences (code-level)
- **No geometry**: no crop/rotate/straighten anywhere in `engine/` or the UI.
- **No selection model**: enhance/preset/download all send `state.images.map(i => i.id)` — always ALL images (`web/app.js:269,288,301`).
- **No image delete endpoint**: `server/main.py` has `DELETE /api/preset/{id}` only; a mis-upload stays in the library until `data/` is wiped by hand.
- **Keyboard**: single `keydown` listener, Escape only (`web/app.js:564`). No prev/next, no before/after toggle key, no zoom/pan (lightbox image is fit-only).
- **No histogram / clipping warnings / EXIF panel** in the lightbox.
- **Enhance options hardcoded**: UI always sends `tone:1, wb:1, denoise:1` and the 강도 slider only scales `skin_smooth/skin_tone` (`web/app.js:274`); the engine's per-stage `EnhanceOptions` are never exposed. The same slider doubles as preset strength.
- **No finishing tools**: sharpening, grain, vignette absent (preset schema has a `grain` field, always 0.0).
- **No rating/culling, no sort control, no settings copy-paste, no undo/redo** (manual state is destroyed by any enhance/preset job by design).

## Root Cause / Findings

The app was scoped as "Evoto-lite auto-correction" — batch color pipeline first. Editing *comfort* lives in the interaction layer that was never in scope: geometry, selection, navigation, and library management. Concretely, per workflow stage:

1. **Cull** — impossible: no rating/reject, no delete, no 100% zoom to judge focus/noise. A real M shoot (100+ frames) cannot be narrowed inside the app.
2. **Compose** — impossible: no crop/rotate/horizon. A 1° tilted horizon (common on a rangefinder without a level) survives into the Leica-frame export, which makes the flagship export feature produce visibly flawed keepers.
3. **Correct** — strong (auto + preset + manual sliders), but all-or-nothing: you cannot enhance only 10 selected photos, cannot skip skin smoothing on street/landscape shots (hardcoded options), and cannot copy one photo's manual settings to its neighbors — each photo is re-slid by hand, which defeats "batch-consistent look" for manual work.
4. **Compare/verify** — partial: before/after slider exists, but no clipping warning means +100 whites silently blows highlights at full res (preview is 1024 px, where clipping is hard to see), and no 100% zoom means denoise strength cannot be judged.
5. **Export** — partial: fixed quality 95, no resize/rename, no per-photo frame choice, always the whole library.

## Recommendations

### P1 — removes daily friction (do these first)
1. **`git pull` on the Windows machine** — manual adjust panel (`992be32`) is not in the local checkout.
2. **Crop / rotate / straighten** in the lightbox: aspect presets (원본/1:1/4:5/3:2/16:9), free rotate ±10° with grid overlay, 90° steps. Store as params in `data/adjust/<id>.json` (same absolute-on-base semantics as sliders); apply before the frame render so exports are composed. This is the single biggest gap.
3. **Selection model**: card checkbox + Shift-click range + 전체선택; enhance/preset/download act on selection (fallback: all). Add `DELETE /api/image/{id}` + card delete button.
4. **Lightbox navigation & zoom**: ←/→ prev-next, `\` hold-to-see-original (LR muscle memory), click or wheel → 100% zoom + drag pan, `0` fit. Esc already works.

### P2 — quality-of-life for judging and batch work
5. **Histogram + clipping warnings** in the lightbox (luma+RGB hist from the preview; `J`-style red/blue overlay for clipped pixels). Cheap: compute client-side on the preview image via canvas.
6. **Settings copy/paste + sync**: "이 사진의 수동 보정 복사" → apply to selected photos (server already renders params on any base; this is one endpoint + UI).
7. **Enhance stage toggles**: checkboxes for 톤/WB/노이즈 제거/피부 (maps 1:1 to existing `EnhanceOptions` — engine change zero); separate the enhance strength from preset strength.
8. **Export options**: quality, long-edge resize, filename pattern, frame per-photo; export selected only.
9. **EXIF info panel** in lightbox (camera/lens/shutter/aperture/ISO — `read_exif_display` already exists for the frame; just surface it).
10. **WB eyedropper**: click a neutral point → temp/tint solve (linear-light gains already in `engine/adjust.py`).

### P3 — bigger bets, do after P1/P2 prove out
11. Rating/flag culling + filter (★, P/X keys) with persistence.
12. Tone curve + HSL per-channel panel (LR-style; heavier UI work).
13. Finishing: output sharpening, film grain (preset `grain` field is already reserved), vignette.
14. Edit history / undo-redo (per-photo param stack instead of single snapshot).
15. DNG/RAW (existing phase 2 plan) — unlocks real highlight recovery, which JPG fundamentally caps.
16. LAN/mobile access (serve on 0.0.0.0 + responsive lightbox) for couch culling on a tablet.

## Conclusion

The engine is ahead of the cockpit: color/tone processing is at Lightroom-Basic parity, but the app still behaves like a batch converter, not an editor — no crop, no selection, no navigation, no delete. Implementing P1 (items 2–4) turns the existing engine into a genuinely comfortable end-to-end tool for an M-shooter's JPG workflow; P2 items are each small because the engine/API layer already carries the needed machinery. Next step: pull `992be32` on Windows, then implement P1 in the order listed.
