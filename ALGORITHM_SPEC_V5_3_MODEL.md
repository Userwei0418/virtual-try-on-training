# ALGORITHM SPEC V5.3 — Phase 1 visual validation

## Execution boundary

Run only Phase 1 and stop for visual sign-off before Phase 2 or Phase 3. Use a separate GPU, preferably a Colab L4. Keep V4.3.1 on `:8768`, `:8769`, and `:8781` online and untouched. Its prior Chrome 720p acceptance was 29.94 FPS displayed and 25.2 FPS minimum over five seconds.

## Phase 1 implementation

1. Strict face, hair, and upper-throat protection
   - Compute `face_core = (face >= 0.52) & (face > clothes + 0.05)` and `hair_core = (hair >= 0.45) & (hair > clothes)`.
   - Expand these cores with a 3×3 ellipse only where `clothes < 0.25`. Intersect the DWpose face convex hull with `(clothes < 0.30) | (face > clothes)`.
   - Protect bare upper-throat skin where `(skin >= 0.58) & (clothes < 0.18) & (y < shoulder_y - 0.22 * span)`.
   - Use the same `strict_identity_keepout` mask for the 127-gray erasure and compositing, with `face_alpha == 0` and no retained white chin rim in `normal_indoor_shirt`.
2. Inside the erased mask, require full replacement for `dilate(old_clothes >= 0.22, 11x11 ellipse) | (new_clothes >= 0.22)`. Set alpha to the maximum of the mandatory mask and its 7×7 Gaussian blur at sigma 1.4. Feather outward only inside the erased mask, and set alpha to zero on the exclusion mask and outside the ROI. This prevents retained dark outerwear at the shoulders when source and replacement RGB happen to be similar.
3. Compute the compact `visible_roi_v53` from person foreground (`parse[1:].sum(-1) > 0.35`) union visible shoulders, elbows, and wrists (landmarks 11–16). Use `pad_x = max(16, round(0.08 * shoulder_span_px))`, `pad_y_top = max(16, round(0.10 * shoulder_span_px))`, and `pad_y_bottom = max(20, round(0.14 * shoulder_span_px))`. Clip to image bounds.
4. Validate six pinned cases in order. Use `oi-38dde2b71edf6611` (collarbone-only desk), `oi-9bbf8af223aa423f` (chest-visible, high-collar fleece), `oi-03feb3e6845bc3aa` (white chef coat), `v12_vid_07_dramatic_sidelight_folds_f005` (Flow), `normal_indoor_shirt`, and `wide_outerwear`.
   - Save a six-row, four-column contact sheet. Columns are original, compact ROI and 127-gray condition, 20-step Base Teacher at 864×576, and unadapted Step-1250 LoRA at 864×576 for three steps. Use the same new conditioning and compositing for both model outputs. Keep black padding and all garment tokens.
   - Save `artifacts_archive/v53/evaluations/agnostic-ab-overview.jpg` and `agnostic-ab-metrics.json`. Include synchronized single-image batch-1 three-step latency, chin white rim, outer shoulder ghost, and face-alpha checks. Inspect the chest-visible high-collar print and collarbone-only shoulder for misplaced logos.
   - Release the separate GPU. Verify the three live listeners remain healthy and archive the Phase 1 code and outputs under `artifacts_archive/v53/` to private GitHub LFS branch `runs/v53-<UTC-timestamp>`. Verify SHA-256 on readback. Exclude private WeChat video and frames.

## Phase 2 plan pending sign-off

Use an L4 with the 20-step 864×576 Base Teacher. Within the desk label pool, allocate 85% to `desk_chest` via `choose_window` without `chin_only_window` slicing. Require `shoulder_y <= 0.45` and `1.0 - shoulder_y >= 0.72 * span_y`. The remaining 15% are extreme collarbone close-ups (`desk_collar`), with a smooth 2 px border transition and no hallucinated shoulder logo.

## Phase 3 plan pending sign-off

Distill the Agnostic Fast-LoRA for 2,000 optimizer steps with a three-step target. Use 75% native 864×576 and 25% 576×384 training. Keep the same agnostic preprocessing at training and inference.
