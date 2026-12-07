# ALGORITHM SPEC V5.3.1 — Gated Teacher, distillation, and release

## Historical V5.3 Phase 1

The initial V5.3 run ended after Phase 1 for visual sign-off. The approved V5.3.1 continuation below defines the current execution order. V4.3.1 on `:8768`, `:8769`, and `:8781` previously measured 29.94 FPS displayed and 25.2 FPS minimum over five seconds at Chrome 720p.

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

## Original Phase 2 plan

Use an L4 with the 20-step 864×576 Base Teacher. Within the desk label pool, allocate 85% to `desk_chest` via `choose_window` without `chin_only_window` slicing. Require `shoulder_y <= 0.45` and `1.0 - shoulder_y >= 0.72 * span_y`. The remaining 15% are extreme collarbone close-ups (`desk_collar`), with a smooth 2 px border transition and no hallucinated shoulder logo.

## Original Phase 3 plan

Distill the Agnostic Fast-LoRA for 2,000 optimizer steps with a three-step target. Use 75% native 864×576 and 25% 576×384 training. Keep the same agnostic preprocessing at training and inference.

## V5.3.1 approved continuation

The V5.3 Phase 1 outputs are historical. Run the sequential gates below on a separate Colab L4. Keep the existing V4.3.1 listeners and inference worker on `:8768`, `:8769`, and `:8781` until a verified Phase 4 cutover.

### Step 1 — Six-image native entry gate

- **Top-edge protection.** Above `floor(shoulder_y - 0.05 * span)`, use the contour-following erase mask alone, without axis-aligned rectangular expansion. Exclude `(background >= 0.60) & (clothes < 0.18) & ((y < shoulder_y) | (y < max(8, round(0.03 * height))))` from gray erasure. In the first 24 rows, count erased, non-target-clothing pixels whose source mean RGB was at least 45 and whose output maximum RGB is at most 18. The count must be zero on all six Teacher outputs.
- **Disoccluded background.** Within editable pixels, keep the union of source clothing (probability at least 0.25, dilated with a 5×5 ellipse), target clothing (at least 0.25), and target skin (at least 0.35) at alpha one. Use a short three-pixel transition beside strict identity or hand protection and keep face alpha zero. Use the 16-pixel exterior unmasked background band to estimate a Gaussian-smoothed RGB offset, clamped to ±28 and applied only to editable target-background pixels. In the rest of the erased ring, set `t = d_out / max(d_core + d_out, 1e-4)` from distance transforms and blend with `0.5 - 0.5*cos(pi*t)`.
- **Clipped hips.** Hips can limit the erasure only when both confidences are at least 0.65, both positions sit inside the frame, and their mean Y is at least `1.05 * span` below the shoulders. Otherwise set `hip_y = height`.
- Run the same six pinned cases on the independent L4 and save `artifacts_archive/v53/evaluations/v531-ab-overview.jpg` and `v531-ab-metrics.json`. Require all five pose-valid cases to have zero face alpha, zero black wedge pixels, raw background PSNR ≥38 dB, and retained old clothing <3.5%. Review the chef's lower torso and the wide outerwear background transition visually. If all checks pass, proceed automatically on the same L4.

### Phase 2 — Full native Teacher labeling

Implement `training/prepare_webcam_v53.py` and `training/teacher_v53.py`. Curate ≥1,250 training and ≥90 validation licensed photo and authorized Flow frames with YCbCr skin/color checks, no synthetic overlays, and SHA-256/pHash isolation from all six blind static poses, the close-up gate, and the 96 held-out Flow frames.

Require desk crops with `1.0 - shoulder_y >= 0.58 * span_y`. For 85% `desk_chest`, use `choose_window` without forced `chin_only_window`, with `shoulder_y <= 0.45` and `1.0 - shoulder_y >= 0.75 * span_y`. The remaining 15% are `desk_tight`, from `0.58 * span_y` up to but excluding `0.75 * span_y`.

Use `visible_roi_v53`, CUDA DWpose on the unmasked ROI, the gray agnostic input, zero padding, and the native 864×576 Base Teacher with 20 steps and guidance 1.5. Require raw background PSNR ≥35 dB, retained original clothing <3%, zero face alpha, and zero top-edge black wedge pixels. Archive all accepted and rejected renders with reasons. Require ≥1,050 accepted training and ≥60 accepted validation pairs before training.

### Phase 3 — Multi-scale Fast-LoRA

Implement `training/distill_fashn_v53.py`. Train Rank-16 `fashn_v15_fast_lora_v53.safetensors` for 2,000 optimizer updates with 3-step unrolled Euler, guidance 1.0, and the same zero-padded agnostic RGB and unmasked DWpose inputs. Allocate 75% native 864×576 updates at RoPE 1.0 and 25% fast 576×384 updates at RoPE 1.5 with projected noise. Use adjacent Flow frames for 20% warm-refresh updates. Use velocity MSE + L1 + 0.35 LPIPS + 3.0 (logo + fabric) + 1.5 Sobel edge + 2.0 old-sleeve erase. Save checkpoints every 250 optimizer updates, validation PSNR/SSIM/LPIPS, and six-image Student progress sheets.

### Phase 4 — Holdout, archive, and gated live cutover

Wire `agnostic_mode="v53"` through FashnV15 and the keyframe worker. Run CUDA DWpose and semantic parsing on the unmasked ROI before agnostic conditioning. Use compact ROI and the V5.3.1 matte in LiveMirror. If `height - shoulder_y_px < 0.45 * span_px`, keep warping the most recent valid keyframe and skip pose-blind refresh. Require existing motion and new agnostic unit tests to pass.

Evaluate the six-case V5.3.1 gate (wide outerwear Student retention <5%), six static blind poses, two 1280×720 close-up holdouts, and 96 held-out Flow frames. Replay `9cbd03bc5ac88deb30e4c41596b83d4d.mp4` from local cache only. Exclude the private video and its frames from all external uploads and artifact archives.

Archive code, manifests, paired and rejected shards, logs, checkpoints, and permitted evaluations under `artifacts_archive/v53/` to a private `runs/v53-<UTC-timestamp>` GitHub LFS branch. Verify every archived file by SHA-256 readback. Require visible quality and identity, L4 keyframe latency ≤1.5 s target with ≤2.5 s ceiling, and Chrome 1280×720 minimum five-second cadence ≥24 FPS with display near 30 FPS. On full clearance, hot-swap `:8781`, `:8769`, and `:8768` to three-step native V5.3 on L4 and verify live Chrome. On a gate miss, preserve V4.3.1 and archive the measured evidence.

### Accelerator fallback and local staging amendment

Stage candidate crops and provenance locally on CPU while the independent GPU request runs. The entry evaluation still gates Teacher labeling and distillation. Its numerical and visual thresholds apply on all authorized accelerators.

Preserve the existing `:8781` Colab session. For a second Colab runtime, try A100, H100, L4, then T4. After transient 503s and a 45-second backoff, retry the pool once in the same order. Use the actual native precision and record the GPU name, precision, and batch in entry and Teacher receipts.

| GPU | Teacher batch | Native precision |
| --- | ---: | --- |
| H100 | 10 | BF16 |
| A100 | 8 | BF16 |
| L4 | 3 | BF16 |
| T4 | 2 | FP16 |

If the Colab sweep is exhausted by 503s, use the authenticated private Kaggle T4 workflow for the entry evaluation. Data-parallel Teacher labeling may use two T4 shards after the numerical and visual checks pass. Merge receipts and enforce the global accepted-pair quota before distilling. Retry an independent Colab A100, H100, and L4 once before Kaggle FP16 distillation. Benchmark the exact three-step 864×576 path on the eventual serving GPU class before authorizing cutover.
