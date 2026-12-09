# V6.0 Arbitrary-garment live try-on with M5 local mode

This supersedes the single-garment V5.3.x plan.

The objective is NOT to train another LoRA for one fixed shirt. The objective is an end-to-end garment-image-conditioned system that can:

1. Train on a diverse library of upper-body garments.
2. Accept a new garment image at runtime.
3. Switch garments without retraining or reloading model weights.
4. Generalize to garments never seen during Teacher labeling or LoRA distillation.
5. Run primarily on a remote L4 when available, with a fully offline Apple M5 fallback.
6. Preserve the currently working live services until all release gates pass.

IMPORTANT CURRENT CONSTRAINT:
There is currently NO authorized cloud GPU. Do NOT request Colab/Kaggle GPUs, retry OAuth, start cloud labeling, or wait for cloud authorization while executing the local phases. Complete all useful M5/CPU work first. Cloud work may resume only after I explicitly say that GPU access and authorization are available.

First inspect the current repository, running services, logs, cached artifacts, and existing specifications. The context below reflects the last observed state; verify it against current code and measurements instead of blindly assuming it is still true.

Write or update ALGORITHM_SPEC_V6_0_ANY_GARMENT.md with this complete plan, current code evidence, decisions, measured results, and resume instructions. Then execute the local phases nonstop. Post a concise Chinese progress update with measured numbers at every phase boundary.

CONTEXT TO VERIFY:
- FASHN v1.5 is garment-image-conditioned through garment_embedder -> garment_tokens in training/fashn_v15.py.
- The existing pipeline may still hardcode one garment, previously dist/assets/field-tee-photo.png in training/teacher_factory.py.
- Garment tokens may be computed only once during FashnV15 initialization.
- The Core ML keyframe path may also bake in one garment.
- Existing Teacher labels and the Step-1250 Fast-LoRA may have seen only that garment.
- A LoRA distilled on one garment must not be treated as garment-general.
- The last observed V6.0 Teacher review reportedly passed only 11/66 cached samples, with large black regions, black_padding_spill, incorrect necklines, and incorrect sleeve shapes. Reproduce and root-cause this before paying for large-scale labeling.
- The :8781 tunnel previously dropped after invalid_grant, and the local :8768/:8769 fallback reportedly produced no neural try-on keyframes. Verify the current live behavior directly.

## PART A — NO-CLOUD-GPU WORK: EXECUTE NOW ON M5 + CPU

### PHASE 0 — Preserve the live system and stop wasteful jobs

- Keep the live V4.3.1 services on :8768, :8769, and :8781 unchanged unless a phase explicitly requires a reversible local fix.
- Do not request Colab or Kaggle GPUs and do not retry OAuth.
- Stop only the obsolete V5.3.1 per-step LFS readback jobs, including prefetch-lfs.py, verify-union.py, and repeated git-lfs fetch jobs if they are still running.
- Preserve all existing local artifacts as historical evidence. Do not delete checkpoints, logs, cached Teacher outputs, or evaluation artifacts.
- From now on, archive and perform SHA-256 readback ONCE at the end of the final release phase. No per-step LFS round trips.
- Record the current service status, GPU/tunnel status, local keyframe behavior, and existing V6.0 progress.

### PHASE 1 — Restore M5 local neural try-on first

The highest immediate priority is to restore actual neural try-on on :8768/:8769, not merely a normal camera/warp preview.

- Verify behavior in Chrome at 1280×720 and record:
  - Whether any neural keyframe arrives.
  - Time to first neural keyframe.
  - Steady-state keyframe interval.
  - Display FPS and minimum 5-second FPS.
  - Current backend: MLX, PyTorch MPS, Core ML, or remote.
- Deploy the already-written “cancel pending local keyframe on disconnect or garment switch” fix after locating and reviewing it.
- Ensure a disconnected remote worker cannot leave the local engine permanently waiting.
- Make the M5 fallback use:
  - 576×384 keyframe canvas.
  - 3-step Fast-LoRA; also benchmark 2-step.
  - MLX when measurably faster than PyTorch MPS.
  - Upper-body ROI crop.
  - Cached garment tokens.
  - Nonblocking browser rendering while a keyframe is being generated.
- Never warp an old garment onto a newly selected garment. A garment switch must immediately invalidate the previous keyframe and warp state.
- Keep V4.3.1 as a tested rollback.
- Targets for this local recovery:
  - First neural keyframe ≤ 8 seconds.
  - Display ≥ 28 FPS.
  - Minimum 5-second FPS ≥ 24.
  - No stale-garment frame after a switch.
- Archive the benchmark JSON and a short visual demonstration or frame sequence.
- If a target cannot be met, report the measured bottleneck and continue with the remaining local work; do not hide the failure.

### PHASE 2 — Root-cause arbitrary-garment Teacher failures before more labeling

Do NOT launch large-scale Teacher labeling against the current pipeline.

Select:
- 12 representative failing cached pairs, including dark tank tops, striped tees, polos, hoodies over light shirts, and examples with black spill or incorrect neckline/sleeves.
- 4 relatively successful pairs as controls.

Run the 20-step Base Teacher on M5 at 576×384 for quality debugging only, using an A/B/C/D matrix:

A. Current V6.0 pipeline.
B. Upstream FASHN v1.5 default preprocessing, including its native person/garment handling and padding, without custom agnostic-v53 preprocessing.
C. Current pipeline, but with a white garment canvas and BORDER_REPLICATE or reflect person padding instead of zero/black padding.
D. Current pipeline with garment category information where supported and the garment photo tightly cropped to its alpha bounding box.

Requirements:
- Keep person image, garment image, seed, resolution, and sampling settings controlled within each comparison.
- Produce a labeled contact sheet and numerical metrics for every variant.
- Separately measure:
  - Black-padding spill.
  - Retained old clothing.
  - Garment color fidelity.
  - Logo/print fidelity where applicable.
  - Neckline consistency.
  - Sleeve-type consistency.
  - Face protection.
  - Outer-mask seam.
- Determine which change actually removes black spill and restores garment shape.
- Prove the finding on all 16 pairs rather than selecting only successful examples.
- If necessary, test a minimal follow-up variant to isolate the root cause, but avoid an unbounded experiment loop.
- Write the root cause, evidence, selected preprocessing path, and remaining limitations into ALGORITHM_SPEC_V6_0_ANY_GARMENT.md.

Also audit the garment library itself:
- Flag black or dark backgrounds, incorrect alpha, visible people/hands/hangers, watermarks, folded or wrinkled garments, non-flat-lay views, and extreme cropping.
- Fix or remove bad garment assets.
- Distinguish garment-source defects from model/preprocessing defects.

### PHASE 3 — Re-calibrate QC using the cached Teacher raws

Re-evaluate all available cached Teacher outputs, including the previous 66-sample review set.

- Separate real defects from false positives.
- Recalibrate checks for:
  - Disocclusion seams.
  - Black-padding spill.
  - Retained old clothing.
  - Face leakage.
  - Garment color and print fidelity.
- Add explicit neckline-type and sleeve-type consistency checks.
- Manually inspect a representative sample from every acceptance/rejection bucket.
- Record thresholds, false-positive examples, false-negative examples, and known limitations.
- A defect in one image is a per-sample rejection reason, never a reason to halt the entire project.
- Use “disocclusion_seam” for an outer-seam luminance step above the final calibrated threshold.

### PHASE 4 — Implement and test the multi-garment runtime locally

FashnV15:
- Add set_garment(image) or an equivalent API.
- Recompute garment_tokens, null_garment_tokens, and active_garment_indices without reloading model weights.
- Add an LRU cache keyed by the garment image SHA-256.
- Ensure cache entries cannot mix garments, resolutions, or incompatible model weights.
- Implement equivalent runtime garment switching for the Core ML and MLX keyframe paths.

Keyframe worker and engine/livemirror_engine.py:
- Accept garment_id per request.
- On a garment change, immediately invalidate the current keyframe, pending work that belongs to the old garment, and warp state.
- Prevent late-arriving old-garment results from being displayed after a switch.

Server:
- POST /garments: upload PNG/JPG, auto-matte when alpha is absent, validate the garment, and return garment_id.
- GET /garments: list the garment library and metadata.
- POST /garment/select: select the active garment.
- Validate file type, size, alpha/mask quality, and malformed input at the external API boundary.

Chrome UI on :8768:
- Add a garment picker with library thumbnails and an upload button.
- Display selection/loading/error state.
- Switching to an uncached garment must show the new garment within one newly generated keyframe.
- Switching back to a cached garment should reuse its garment tokens immediately.

Tests:
- Switching garments changes the generated output.
- Token-cache hits occur and avoid recomputation.
- No stale-garment frame appears after a switch.
- Late old-garment responses are discarded.
- Invalid garment uploads are rejected safely.
- Existing single-garment behavior remains available only as a regression fixture, not as the product architecture.

### PHASE 5 — Fix compositing seams on CPU

In training/agnostic_v53.py, agnostic_edit_matte:

- Replace the ±28 RGB clamped background offset with boundary-anchored Poisson blending or Laplacian-pyramid blending from the exterior unmasked band, without the previous cap.
- Re-composite the six cached V5.3.1 Teacher raw outputs.
- Check that the wide_outerwear left-shoulder step at x=340..360, y=25 is below 12 RGB.
- Do not treat this single case as a global blocker.
- In later labeling, reject individual samples whose calibrated outer-seam luminance step exceeds 12 RGB with reason “disocclusion_seam”.

### PHASE 6 — Build the licensing-safe multi-garment library on CPU

Build data/garments_v60/ containing:
- At least 300 TRAIN garments.
- At least 40 HELD-OUT garments that are never used in Teacher labeling or distillation.
- A garment-only flat-lay or ghost-mannequin image for every garment.
- A true alpha mask.
- A manifest row containing SHA-256, perceptual hash, category, source, and license.

Scope is upper-body garments for a waist-up mirror:
- T-shirts.
- Long-sleeve tees.
- Shirts/blouses.
- Polos.
- Hoodies/sweatshirts.
- Knitwear.
- Jackets/coats.
- Tank tops.
- Upper part of dresses.

Coverage requirements:
- At least 15 garments per category.
- Dark, light, and saturated colors.
- Solid, stripe, check, floral, large-graphic, and text prints.
- Thin and thick fabrics.
- Diverse necklines and sleeve lengths.

Allowed sources:
- Generate flat-lay garment images with the available ImageGen tooling, using a consistent photographic style while varying type, color, pattern, print, neckline, and sleeves.
- CC0 or otherwise commercially usable product photos with the license and source recorded.
- If I provide an authorized local garment library, prefer those real images where suitable.

Do NOT use VITON-HD, DressCode, or other non-commercial research datasets for training.

Reject assets containing models, hands, hangers, watermarks, invalid alpha, or unsuitable views.

Keep field-tee-photo.png in TRAIN. Use perceptual-hash isolation plus visual review to keep HELD-OUT garments distinct from every TRAIN garment.

### PHASE 7 — Prepare, but do not execute, one-command GPU resume

Create one resumable command/script that, only after my explicit authorization:

1. Re-authenticates or verifies existing authorization.
2. Detects available Colab/Kaggle GPU capacity.
3. Verifies remote and local V6.0 progress.
4. Uses the FIXED Teacher preprocessing established in Phase 2.
5. Regenerates only missing, invalid, or obsolete labels.
6. Continues QC -> distillation -> evaluation -> release.
7. Supports independent Colab H100/A100/L4/T4 and, where available, Kaggle 2×T4 sharding.
8. Can resume after disconnection without duplicating completed work.
9. Does not upload the private WeChat video or any private evaluation media.

After Phase 7, pause cloud execution and give me a Chinese report containing:
- Restored local try-on status and measured performance.
- Teacher root cause and before/after contact sheet.
- Final QC thresholds.
- Multi-garment runtime and UI status.
- Garment-library count and licensing status.
- Remaining blockers.
- Estimated GPU hours and expected accepted-pair count once resumed.

## PART B — CLOUD GPU WORK: EXECUTE ONLY AFTER EXPLICIT APPROVAL

### PHASE 8 — Feasibility benchmarks before labeling spend

Use an independent Colab GPU, trying H100 -> A100 -> L4 -> T4. Do not assume a GPU is available until verified.

Measure with batch 1 and CUDA synchronization:
- 3-step latency at 864×576 and 576×384 on L4 and on the training GPU.
- Garment-token encoding time for a new garment image.
- Cached garment-switch cost.
- 20-step Teacher throughput in images/hour at native 864×576.

Write v60-feasibility.json.

If L4 3-step 864×576 median latency exceeds 2.5 seconds:
- Make 576×384 the serving keyframe size while retaining 864×576 for Teacher labeling.
- Benchmark torch.compile, TensorRT, and fp8 where practical.
- Record quality and latency effects.
- Choose the fastest configuration satisfying ≤2.5 seconds without unacceptable quality loss.

Use measured Teacher throughput and remaining compute units to calculate:
- Labeling budget.
- Planned pair count.
- ETA.
- Expected checkpoint/resume overhead.

### PHASE 9 — Multi-garment Teacher labeling

Pair each curated person crop with 3–4 randomly sampled TRAIN garments.

Use:
- Existing staged 1,415 train / 101 validation persons after verifying counts and integrity.
- Additional licensed person photos and authorized Flow frames only if the compute budget permits.
- Native 864×576 Base Teacher.
- 20 sampling steps.
- Guidance 1.5.
- Agnostic-v53 conditioning with the corrected preprocessing.
- No black/zero padding where the root-cause experiments show it causes defects.

Balance garment categories and ensure every TRAIN garment appears at least 10 times where budget permits.

Targets:
- ≥4,000 accepted training pairs.
- ≥250 distinct training garments.
- ≥300 accepted validation pairs.

If the measured budget cannot reach these targets, use the largest feasible dataset, but do not proceed to full distillation with fewer than:
- 2,500 accepted training pairs.
- 200 distinct training garments.

Per-sample acceptance:
- Raw background PSNR ≥35 dB for label QC.
- Retained old clothing <3%.
- Face alpha = 0.
- No top-edge black wedge.
- No black-padding spill.
- No disocclusion seam.
- Correct neckline and sleeve type.
- Garment fidelity based on logo/print-crop LPIPS and mean color ΔE under the garment mask.
- Calibrate fidelity thresholds on the first 200 corrected labels and document them.
- Archive rejected samples with machine-readable rejection reasons.

HELD-OUT garments and HELD-OUT persons are strictly blind:
- Never use them for training labels.
- Never use them to tune checkpoints or thresholds.
- Use them only for final evaluation.

### PHASE 10 — Garment-agnostic Fast-LoRA distillation

Implement training/distill_fashn_v60.py starting from the verified Step-1250 weights.

Configuration:
- Rank 32.
- 3-step unrolled Euler student.
- Guidance 1.0.
- Sample the garment independently per batch.
- Number of updates = max(6,000, 1.5 epochs of accepted pairs).
- 75% of updates at the selected serving keyframe size.
- 25% at the other keyframe size.
- Include 20% adjacent-Flow-frame warm refresh.

Loss:
- Velocity MSE.
- L1.
- 0.35 × LPIPS.
- 3.0 × (logo + fabric fidelity).
- 1.5 × Sobel edge.
- 2.0 × old-sleeve erase.

If the 3-step Student visibly plateaus below the Teacher on unseen garments by update 3,000, add a DMD2-style distribution-matching or adversarial loss rather than merely extending regression.

Checkpoint every 500 updates.

At every checkpoint, report validation metrics separately for:
- SEEN garments.
- UNSEEN garments.

Do not select a checkpoint using final held-out evaluation data.

### PHASE 11 — Export and optimize the M5 local mode

The final V6.0 Fast-LoRA must also run fully offline on this Apple M5.

Export through:
- MLX, preferred where faster and numerically stable.
- Core ML as an additional supported path.

Benchmark:
- 576×384 keyframes.
- Both 2-step and 3-step generation.
- Int8 and/or 4-bit weight quantization.
- Upper-body ROI crop.
- Cached garment tokens.
- Isolated execution and execution while Chrome 720p is running.

M5 targets:
- Keyframe ≤2.0 seconds isolated.
- Keyframe ≤3.5 seconds under Chrome load.
- Display ≥28 FPS.
- Minimum 5-second FPS ≥24.
- Garment switch ≤1 new keyframe.
- Cached garment token encoding = instant reuse.
- No visible old-garment frames after a switch.

Check that quantization does not cause unacceptable garment-color, print, face, or temporal-quality regressions.

Keep the remote L4 path as primary when reachable and automatically fall back to M5 when disconnected. Reuse the existing remote_url fallback mechanism if suitable.

## PART C — FINAL EVALUATION, ARCHIVE, AND GATED CUTOVER

### PHASE 12 — Evaluation

Evaluation set:
- ≥40 held-out person images, including bulky outerwear, side poses, hands over chest, and low light.
- ≥40 held-out garments.
- The six legacy pinned cases.
- Two 1280×720 close-ups.
- 96 held-out Flow frames.
- The private WeChat video replayed from local cache only; never upload it.

Compare the 3-step Student against the 20-step Teacher.

Report separately for seen and unseen garments:
- LPIPS to Teacher.
- Garment-fidelity LPIPS.
- Garment mean color ΔE.
- Retained old clothing.
- Face alpha.
- Body-silhouette IoU change versus source, to detect slimming or body-shape changes.
- Temporal flicker on Flow frames.
- Garment-switch latency.
- L4 keyframe latency.
- M5 isolated and Chrome-loaded keyframe latency.
- Chrome display FPS and minimum 5-second FPS.

Do not use composited background_psnr as a final release gate.

Produce a contact sheet of at least 24 unseen-garment results for visual review. Include failures; do not cherry-pick.

Release gates:
- Unseen-garment quality metrics are within 15% of seen-garment metrics.
- Retained old clothing <5% on all evaluated cases.
- Face alpha = 0.
- No stale garment after switching.
- L4 keyframe latency ≤2.5 seconds, target 1.5 seconds.
- Garment switch completes within one new keyframe.
- Chrome 1280×720 minimum 5-second cadence ≥24 FPS, with display near 30 FPS.
- M5 local targets in Phase 11 are measured and reported; if not met, clearly mark local mode as below target rather than claiming success.
- Teacher quality and garment fidelity must be visually credible, not merely numerically accepted.

### PHASE 13 — Single archive and cutover

Archive ONCE to the configured PRIVATE GitHub LFS branch:

runs/v60-<UTC-timestamp>

Include:
- Code.
- ALGORITHM_SPEC_V6_0_ANY_GARMENT.md.
- Garment manifests and licenses.
- Dataset manifests and shard metadata.
- Logs.
- Checkpoints.
- Feasibility and benchmark JSON.
- Permitted evaluation results and contact sheets.
- QC rejection statistics.
- SHA-256 manifest and readback results.

Do not archive private media that is not authorized for remote storage.

If ALL release gates pass:
- Hot-swap :8781, :8769, and :8768 to V6.0.
- Enable the garment picker.
- Verify live Chrome with at least five garment switches, including an uploaded garment, an uncached library garment, and a cached garment.
- Verify remote-L4 -> M5 fallback and recovery.
- Preserve a tested V4.3.1 rollback.

If ANY gate fails:
- Keep V4.3.1 live.
- Do not present V6.0 as released.
- Archive the evidence.
- Report the exact failed gate, measured values, expected values, and recommended next action.

EXECUTION RULES

- Execute all no-GPU phases now without waiting for OAuth or cloud authorization.
- Do not silently switch back to a single fixed garment.
- Do not describe category-specific training as arbitrary-garment support unless runtime garment-image conditioning and unseen-garment evaluation both work.
- Never fabricate benchmarks, label counts, garment counts, licenses, or evaluation results.
- Never pin a global halt on one bad image; convert per-image defects into per-sample rejection reasons.
- Keep progress updates concise, in Chinese, and include measured numbers.
- Preserve the live service and private evaluation media throughout.

## Prior measured results

### T4 feasibility measurement

On native CUDA FP16, the single T4 ran the 864×576 20-step Teacher at 87.05 images/hour with batch two, including pose and conditioning prep and before QC or archive I/O. Peak Teacher memory was 3.54 GiB. The batch-one three-step medians were 3.158 s at 864×576 and 1.036 s at 576×384. The earlier balance was 2,394.40 units, and that T4 added about 1.32 units/hour. Those are historical observations. See [T4 feasibility](artifacts_archive/v60/evaluations/v60-feasibility-t4.json).

## Independent L4 and curation results

The fresh L4 measured 1,184.71 ms at 864×576 and 426.64 ms at 576×384, batch one with CUDA synchronization. Cold garment selection measured 70.12 ms native and 55.47 ms fast. Cached selection measured 26.76 ms native and 20.82 ms fast. Keep the native 864×576 serving canvas and allocate 75% of distillation updates there. The L4 passed the prescribed ceiling without an optimized serving fallback.

On L4 BF16, batch three, native Teacher throughput was 202.66 images/hour including pose and agnostic preparation, before QC and archive I/O. The validated assignment plan contains 5,660 training and 404 seen validation attempts, four per person, over 374 training garments with at least ten attempts per garment. All 6,064 attempts would take approximately 29.9 L4 hours before curation, checkpointing and interruptions, consuming about 81.7 marginal compute units at the observed rate. Calibration on the first 200 attempts sets the measured garment-fidelity thresholds.

The library contains 374 training garments and 46 held-out garments. Each of the nine categories contains at least 22 assets. It combines built-in ImageGen flat-lays with a pinned CC0 Clothing Dataset snapshot and a manual contact-sheet review of alpha trims. Seven pairs were excluded for cross-split perceptual similarity. ImageGen prompts covered an ivory linen blouse, blue fleece hoodie, amber/navy plaid jacket, rust wool knit, burgundy floral tank, blue sun-and-wave T-shirt, and green striped rugby polo, all isolated overhead product photos. The original black field tee remains in train.

The opt-in Chrome frontend uses a fresh WebSocket per garment, immediately clearing the prior patch. An isolated Chrome preview completed five library selections and one JPEG upload with automatic matting. Automated checks also confirmed a cache hit and that the new stream's first frame carried no stale keyframe. The Chrome preview used the baseline service for the UI smoke and did not exercise a live camera or establish release latency.

## Local review while cloud labeling is paused

CPU re-compositing of the same 66 cached Teacher renders gave 12 numerical precheck passes with the original QC and 11 with the revised QC. The revised seam metric removes pre-existing scene contrast where both sides were originally background. The padding check requires a wide near-black region with a near-zero core reaching the top or bottom of the active crop. It flagged 20 renders, including the black bands on the pale hoodie and striped tee that the original QC passed. The dark knit pictured in row 03 cleared the refined padding check. The 12 RGB seam ceiling and 3% retained-clothes ceiling are unchanged. Face alpha was zero in all 66 samples.

The residual-clothes metric flagged 34 samples, and the seam metric flagged 31. Reasons overlap. The geometric passes still include garment construction errors, including the tank in row 37 rendered with the source hoodie silhouette. Keep collar, sleeve and print review in the planned 200-sample calibration before treating any provisional LPIPS or ΔE quantile as an acceptance threshold. No cached label was used to train weights during this review. See [per-pair metrics](artifacts_archive/v60/evaluations/offline-calibration-final/metrics.json) and [example comparisons](artifacts_archive/v60/evaluations/offline-calibration-final/review-07.jpg).

With the remote tunnel unavailable, the previous V4.3.1 M5 fallback reached the 170-second Chrome 720p startup limit with 3,503 camera display updates and zero neural paints. Sampling after disconnect found the originating local inference still running in an MPS linear layer. The prior test found no steady-state five-second window. See the [Chrome failure receipt](artifacts_archive/v60/evaluations/m5-fallback-chrome-720p-failure.json).

### M5 recovery measurements on December 8

The restored loopback service uses the verified Step-1250 checkpoint, a 576×384 canvas, three CFG-free steps, upper-body ROI selection, and an MLX FP16 backend. The original adapter metadata describes a four-step training schedule. Running three steps is a local serving decision. The isolated repeated keyframe took 5.83 s on MLX and 7.58 s on PyTorch MPS with the same seed and image. The matching saved outputs measured 51.87 dB PSNR and 0.19/255 mean absolute RGB error. Removing the remote URL means reconnect backoff never sits in the local keyframe path. Closing or replacing the WebSocket cancels pending generation at a transformer or denoising boundary.

The first Chrome 720p recovery replay measured 31.24 s to the first neural frame, 26.20 display FPS and 21.60 FPS in the lowest five-second display window. After adding model warm-up and bounded DWPose CPU pools, the replay measured 14.65 s to the first neural frame, 28.10 display FPS and 26.00 FPS in the lowest five-second display window. The measured interval between two steady keyframes was 6.89 s. Actual generated-plus-tracked try-on paints averaged 22.38 FPS with a 17.40 FPS minimum five-second window. The ≤8 s first-frame and ≥24 effective-update gates are still open. The original V4.3.1 settings and checkpoint remain available through the local rollback command. See [initial recovery results](artifacts_archive/v60/evaluations/local-fallback/chrome-720p.json) and [tuned results](artifacts_archive/v60/evaluations/local-fallback/chrome-720p-tuned.json).

The slowest five-second tracking window in the tuned replay had 130 camera paints, 91 frames sent, 88 tracking replies and 87 tracking paints. There was a 1.25 s gap between server replies. The reported tracking-model p95 was 59.08 ms and the server-frame p95 was 242.01 ms. The cadence loss occurs before the browser paints the returned tracking patches. See the [capture and transport breakdown](artifacts_archive/v60/evaluations/local-fallback/chrome-720p-cadence-breakdown.json).

A final 30-second foreground Chrome playback against the actual loopback ports produced genuine MLX try-on frames. Display averaged 29.19 FPS with a five-second minimum of 27.80. Effective try-on paints averaged 27.33 FPS with a five-second minimum of 22.60. The first neural keyframe took 41.49 s, and the measured interval between two steady keyframes was 15.47 s. The latest measurement therefore passes both display gates and misses the first-frame and effective minimum-window gates. The two runs show startup and keyframe latency variability on this machine. See the [final replay JSON](artifacts_archive/v60/evaluations/local-fallback/chrome-720p-final-replay.json) and [saved Chrome frame](artifacts_archive/v60/evaluations/local-fallback/chrome-720p-final-preview.jpg).

On the same M5 close-up and seed, two-step generation measured 4.74 s and 12.14 s. Three steps measured 6.67 s and 5.59 s. The two-step result visibly lost one peak of the twin-mountain print and had 26.36 dB PSNR against the three-step rendering. Continue serving three steps. See the [two-step comparison](artifacts_archive/v60/evaluations/local-fallback/mlx-two-vs-three-steps.jpg) and [timings](artifacts_archive/v60/evaluations/local-fallback/mlx-two-vs-three-steps.json).

The opt-in garment preview at `http://127.0.0.1:8768/?garments=preview` uses loopback uploads and a garment-specific WebSocket. The API smoke accepted five library selections and one JPEG upload, and rejected a malformed PNG with HTTP 422. A direct connection to the selected-garment WebSocket produced its first nonempty neural patch in 16.74 s, and the server observed reuse of that garment's cached tokens. The Chrome picker replays timed out before the first selected-garment paint after 65 s with movement and 50 s with the still close-up, so consecutive live switching is unverified. The Fast-LoRA weights are the single-garment Step-1250 checkpoint. See the [preview receipt](artifacts_archive/v60/evaluations/local-fallback/garment-picker-recovery.json) and [selected-garment server receipt](artifacts_archive/v60/evaluations/local-fallback/garment-picker-loopback.json).

The rollback command started the V4.3.1 loopback service on a separate test port with MPS and the original checkpoint fingerprint. Startup health became available after 58.08 s while the matrix was using the machine. The rollback smoke covered startup and configuration. See [rollback health](artifacts_archive/v60/evaluations/local-fallback/rollback-health.json).

The CPU seam recheck reproduced six zero-wedge composites from the original cached Teacher renders. The left shoulder window on `wide_outerwear` measured a 1.00 RGB edge-to-edge step and a 1.67 RGB maximum adjacent step. All five pose-valid cases passed their numeric re-composition prechecks again. See the [seam recheck](artifacts_archive/v60/evaluations/cached-seam-v532-recheck.json).

### Library quarantine and split isolation

The 420-image original catalog passed per-file SHA-256, alpha-mask and perceptual-hash checks. Sources were 412 CC0 records and eight project-generated records. Visual review quarantined 34 assets for visible hangers, non-flat-lay or folded views, broken sleeve alpha, or a tank-top label with visible sleeves. The active catalog contains 342 training and 44 final holdout garments, spanning nine categories. The raw assets and initial manifest remain available for traceability. See the [library audit](artifacts_archive/v60/evaluations/garment-library-review/library-audit.json) and the [visual quarantine](data/garments_v60/quality-exclusions.json).

Offline plan verification yielded 5,660 training and 384 validation attempts over 324 training garments. Eighteen additional garments support development unseen-style evaluation. Forty final person jobs are disjoint from the labeling plan. Reaching 4,000 and 300 accepted pairs from these inputs requires 70.7% training acceptance and 78.1% validation acceptance. At the prior pre-QC rates, attempting this plan takes 29.8 L4 hours or 69.4 single-T4 hours. Two T4s provide an idealized 34.7 hours of wall time before quotas, staging and I/O. Distillation and full holdout computation are separate, and their elapsed times for the corrected recipe remain unmeasured.

### Cached QC decisions

All 66 raws were re-composited and measured locally. Pose-aligned semantic checks had upper-arm evidence for 55 cases and a usable neckline profile for 49. The new checks flagged eight sleeve mismatches and one excessively deep neckline, including two of the 11 prior numerical passes. Use the garment alpha and visible pose together for shape review. A tank or polo can still fail visually when the relevant arm or collar is hidden, and a six-class mask cannot distinguish individual collars or prints by itself. Row 16 retains the original orange graphic despite low same-pixel residue. Row 32 triggers the color-only residue metric at about 14% although the old white jersey and trim are visibly gone. Retain the individual defect and review annotations. See the [66-case QC review](artifacts_archive/v60/evaluations/offline-calibration-shape/review-and-thresholds.json).

The cached review thresholds are 35 dB minimum raw background PSNR, 3% old-clothes review, zero face alpha and edge-black pixels, and 12 RGB maximum added disocclusion seam. The sleeve rule flags a sleeveless garment when the visible upper arm is at least 78% cloth, or a long-sleeve garment when it is at least 65% skin and at most 22% cloth. The deep-neck rule uses two supported torso rows with at least 62% skin and at most 20% clothing. Cached fidelity review triggers are LPIPS above 0.63 or color ΔE above 15. Use the first 200 corrected native Teacher labels to establish production fidelity cutoffs.

### Completed 16-pair Base Teacher comparison on M5

The local comparison re-rendered 12 previously failing pairs and four prior-pass controls on MLX FP16 at 576×384. Each row used the same original photo, sample garment, deterministic noise seed, 20 Euler steps, and guidance 1.5. B ran the official FASHN v1.5 preprocessing inside the same person ROI, using a separate diagnostic parser on the Mac and the same MLX sampler. D tightened the alpha extent and requested the category where the upstream label embedding supports it. FASHN's category embedding groups polos, tees, tanks, sweaters and jackets under tops. It has no individual sleeve or collar labels.

| Mode | Automated black-spill flags | Raw background below 35 dB | Seam flags | Numeric precheck passed | Neckline and sleeves both visually correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, V6.0 gray condition and black padding | 6/16 | 1/16 | 4/16 | 5/16 | 1/16 |
| B, upstream preprocessing | 2/16 | 16/16 | 11/16 | 0/16 | 1/16 |
| C, white garment canvas and replicated person border | 0/16 | 0/16 | 8/16 | 5/16 | 1/16 |
| D, tight garment alpha crop and available category | 6/16 | 0/16 | 7/16 | 3/16 | 1/16 |

White garment padding and replicated person borders removed the broad black region on the pale green hoodie, striped tee, and floral camisole. The hoodie becomes off-shoulder, the stripe panel falls to the base of the crop, and the camisole still becomes a covered-shoulder top. In the floral case the numerical edge-black check missed A and D despite the obvious dark torso. A measured ΔE 49.45 and C measured ΔE 6.44. Case 29, a cached native polo control, loses both short sleeves in A, C and D at the smaller 576×384 size. Treat the 16-pair comparison as a controlled preprocessing diagnosis on the fast canvas. Native 864×576 acceptance still needs its own calibration, and the 12 hard cases and four controls cannot estimate the production acceptance rate.

Only changing the garment canvas to white left 83,972 and 61,079 black-spill pixels on the hoodie and striped-tee probes. Only replicating the person border reduced both counts to zero, from 67,055 and 93,109 in A. This isolates the black person-ROI padding in the two controlled probes. F also leaves a deep opening on the pale hoodie. Retain `white_replicate` as the measured padding correction and keep independent garment construction gates. Across A through D every one of the 64 composited renders preserved zero face alpha. See the [padding factor checks](artifacts_archive/v60/evaluations/teacher-padding-isolation/matrix-overview.jpg).

G retained C's padding, pose and seed and replaced only the gray agnostic RGB condition with the untouched person ROI. Both probes regained shoulder coverage. The striped tee regained a recognizable neck and upper-sleeve outline with pink artifacts, and the pale hoodie kept the original crew-neck outline rather than the target hood. Raw background PSNR fell to 10.14 and 16.20 dB from 53.13 and 50.75 dB in C. The two probes share a wearer. They isolate loss of shoulder context from gray-mask conditioning for that close-up, while garment construction and background preservation still lack a jointly acceptable recipe. Keep `resume_ready=false` until a corrected native calibration preserves both. C's automatic shape scoring had upper-arm evidence in 11 pairs and neckline evidence in 11. It flagged three sleeve errors. The complete visual review found substantially more construction defects. See the [agnostic mask probes](artifacts_archive/v60/evaluations/teacher-mask-isolation/matrix-overview.jpg), [hash-checked aggregate](artifacts_archive/v60/evaluations/teacher-ablation/summary.json), [automatic shape measurements](artifacts_archive/v60/evaluations/teacher-ablation/shape-metrics.json) and [resume gate](artifacts_archive/v60/evaluations/teacher-preprocessing-decision.json).

See the [before and after matrix](artifacts_archive/v60/evaluations/teacher-ablation/matrix-overview.jpg), per-mode sheets [A](artifacts_archive/v60/evaluations/teacher-ablation/A-overview.jpg), [B](artifacts_archive/v60/evaluations/teacher-ablation/B-overview.jpg), [C](artifacts_archive/v60/evaluations/teacher-ablation/C-overview.jpg) and [D](artifacts_archive/v60/evaluations/teacher-ablation/D-overview.jpg), and the [case-level visual review](artifacts_archive/v60/evaluations/teacher-ablation/visual-review.json).

### Prepared resume command

After renewed authorization and a completed local preprocessing decision, use `.venv/bin/python -m training.resume_v60 --provider colab --user-authorized-cloud`. The alternative is `--provider kaggle` with an authenticated Kaggle CLI and a verified 2×T4 assignment. The launcher verifies the previous run, resumes a recipe-scoped ledger, restores deterministic IDs and seeds, and runs labeling, QC, distillation, and holdout evaluation. The final local visual and Chrome evidence must clear the release gate before an archive can be sealed. The private replay is read and written under `.cache` on this Mac. The dry input staging test checked 4,059 files with zero private media members. This launcher has not requested a session or exchanged credentials. See the [local staging receipt](artifacts_archive/v60/evaluations/resume-local-preflight.json).

The 29.8 L4 or 69.4 T4 GPU-hour estimate covers the 6,044 planned labeling attempts at historical native throughput. An assumed 5–10 seconds per optimization update would add 8.3–16.7 GPU-hours for 6,000 updates. Measure the corrected recipe before budgeting that phase. The 1,960-pair final comparison also requires separate Teacher and student sampling. Generating only those Teacher renders at the old L4 batch-three rate would consume another 9.7 GPU-hours, and the current evaluator renders them one at a time. Budget additional time for evaluation, interruptions and archive I/O. The yield needed from the labeling plan is 70.7% train and 78.1% validation to reach 4,000 and 300 accepted images. No production yield is established by the hard-case local matrix.

## Native upstream reference on M5

The earlier A/B/C/D experiment used the 576×384 MLX FP16 port for all four modes, including upstream preprocessing in B. It establishes the padding result at that canvas. It does not establish the native model's garment construction capability.

Run the pinned upstream pipeline at 864×576 on the original 16 pairs and four additional numerical controls (03, 12, 24, 27). Fix each person's ROI, garment, and original 63-bit seed. Store the same native starting noise for matching R1, R4 and R5; check R2 and R3 use the same seeded draw. Use the unchanged upstream `TryOnPipeline.__call__` and `_sample` in R1, R2 and R3. Its positional embedding module computes the original FP64 RoPE on the CPU because MPS cannot construct FP64 tensors. Main PyTorch inference uses MPS with the selected precision recorded. The official human parser is used for the local reference. Its model card carries the NVIDIA SegFormer terms. In maskless flat-lay inference the upstream masking functions return the input unchanged, so a future production equivalence test can remove the unused parser without changing image conditioning. A masked production configuration needs a license-compatible parser and a fresh fidelity comparison. See the [upstream source](https://github.com/fashn-AI/fashn-vton-1.5) and [parser model card](https://huggingface.co/fashn-ai/fashn-human-parser).

| Mode | Settings |
| --- | --- |
| R1 | PyTorch upstream maskless, flat-lay, 30 steps, guidance 1.5, skip CFG on the last step |
| R2 | R1 with the upstream person mask |
| R3 | R1 with 20 steps |
| R4 | Native MLX FP16, current v53 gray condition and white garment/replicated person padding, 20 steps |
| R5 | R1 preprocessing and recorded noise through the native MLX FP16 sampler |

Score raw and composited outputs separately for neckline, sleeve length, silhouette, print, old garment residue, face change and body change. Preserve visible coverage ambiguity. Native masked and maskless scores share the main 16-pair denominator. The four additional examples are reported separately. Maskless compositing keeps strict identity/hand exclusions and allows the generated garment beyond the old clothing mask. Raw scene background PSNR is diagnostic for these modes. Example 04 took 717.11 s in FP32 and 329.09 s in BF16. The two raw images match at 51.40 dB. The pale hoodie had no edge-black wedge and recovered shoulder coverage, with a stand collar instead of the target hood structure. FP32 raw and final background PSNR were 31.00 and 100.00 dB, and final face alpha was zero. Use BF16 for the complete PyTorch matrix. Keep the FP32 first image as a separately recorded precision control. See the [precision comparison](artifacts_archive/v60/evaluations/teacher-native-reference/precision-comparison.json), [FP32 first render](artifacts_archive/v60/evaluations/teacher-native-reference-fp32-smoke/R1-overview.jpg) and [BF16 first render](artifacts_archive/v60/evaluations/teacher-native-reference-bf16-smoke/R1-overview.jpg).

R1's 16 original pairs have been inspected. Both raw and composited structure counts are 3/16, below the 12/16 adoption threshold. The 29 Polo regained the collar and short sleeves; the 52 floral camisole kept a recognizable print on an incorrect crew-neck, covered-shoulder shirt. Case 38 retained the original white stand collar in both versions. These are findings for the native maskless default. R2 masking and the other comparison modes are evaluated separately. See the [R1 sheet](artifacts_archive/v60/evaluations/teacher-native-reference/R1-overview.jpg) and [per-part reviews](artifacts_archive/v60/evaluations/teacher-native-reference/visual-review.json).

R2's 20 pairs are inspected. Both raw and composited structure counts are 2/16 on the primary set and 1/4 on the additional controls. The per-pair median is 237.22 seconds. All 20 seeds and native starting-noise hashes match R1. Both native official modes meet the low-fidelity branch in the decision rule. Keep the production Teacher gate closed and finish R3 through R5 before attributing differences to steps, preprocessing, or the MLX port. The follow-up compares a tighter garment alpha crop and matched on-model garment photos. A local FLUX.2 Klein 4B Q6 edit checks whether a second reference can solve selected failures. Its originating 4B weights are Apache-2.0. No generated reference or alternative output enters the training ledger. See the [R2 sheet](artifacts_archive/v60/evaluations/teacher-native-reference/R2-overview.jpg) and [FLUX.2 Klein 4B model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B).

R3 at 20 steps passed the same three main cases (32, 18, 29) and additional control (27) as R1 in both raw and composited form. All 20 noise hashes matched. Median wall time fell from 288.94 seconds in R1 to 186.23 seconds in R3. Both settings misrendered the 56 square-neck tank top and 52 floral camisole as garments with shoulder or sleeve panels. The matched native comparison rules out a simple step-count rescue for these inputs. See the [R3 sheet](artifacts_archive/v60/evaluations/teacher-native-reference/R3-overview.jpg).

R4 at native resolution passed cases 32 and 29 of the 16 main cases and control 27 in both raw and composited versions. Median time was 128.29 seconds. Both 56 and 52 restored bare shoulders with incorrect strap geometry. Case 19 became a tube top with exposed shoulders. Native resolution with the gray agnostic mask and replicate padding still fails the structure gate. See the [R4 sheet](artifacts_archive/v60/evaluations/teacher-native-reference/R4-overview.jpg).

### Hybrid Official Teacher decision on December 8

The user selected FASHN v1.5 for the next V6.0 Teacher iteration. Keep the original 20-pair reference counts and show sleeve visibility separately. Cases with cuffs or armholes outside the image require additional context to determine sleeve correctness. They provide evidence for visible collar, texture, and old-clothing behavior. The new comparison uses the available parent frames for 04, 35, 50, 56, 52 and 63. It records the original and widened scale, visible elbows and available torso below the shoulders. Keep both shoulders, at least one observable upper arm to the elbow, and at least 0.85 shoulder spans below the shoulder midpoint. A frame that lacks that context is ineligible for Hybrid labeling. During eventual live integration the last valid keyframe can still be tracked while the subject is too close.

The staged arbitrary-garment stream shares the upper-body framing criterion and crop anchors with the Hybrid evaluator. It keeps the current keyframe for the selected garment while waiting for usable pose. A newly selected garment with insufficient context leaves the live image visible until the shoulders and an elbow are in frame. The runtime retains the lower frame when the hips are missing or unreliable to avoid the horizontal garment cut visible in development case 05. The experimental 18-pair comparison retains its original crop for a matched Teacher and adapter evaluation.

All 100 native reference renders are verified against their source, garment, raw-output, composite-output and noise hashes. The fixed-denominator and visibility counts are the same for raw and composited images in this run.

| Reference | Main joint passes | Main pairs with both parts visible | Extra controls passed | Sleeve endpoints unobservable across 20 | Median seconds |
|---|---:|---:|---:|---:|---:|
| R1 | 3/16 | 11 | 1/4 | 7 | 288.94 |
| R2 | 2/16 | 11 | 1/4 | 7 | 237.22 |
| R3 | 3/16 | 8 | 1/4 | 10 | 186.23 |
| R4 | 2/16 | 9 | 1/4 | 8 | 128.29 |
| R5 | 3/16 | 11 | 1/4 | 7 | 296.04 |

Across the six specified waist-up cases (07, 18, 23, 27, 29 and 32), R1, R3 and R5 pass 4/6 and R2 and R4 pass 3/6. R3 retains the sleeve on 23 and the graphic on 32. Case 07 retains part of its print on the official path and still fails its Polo neckline.

R5 reproduces R1's neckline and sleeve ratings on all 20 pairs. The raw ROI cross-runtime median is 46.85 dB PSNR and 0.99613 SSIM. Case 50 shifts the hood rim, zipper tab and graphic at 21.92 dB while retaining the same structure rating. R5's run took slightly longer at the median, so these timings do not establish an MLX speedup for the official 30-step schedule. All 100 composited outputs had zero measured face alpha. R4 leads raw background preservation and still loses the 07 print and the 23 raised-arm sleeve. The controlled 20/30 comparison kept the same joint passes. The existing mask isolation probes show that masking can remove shoulder context. Changing both resize and RoPE geometry in earlier 576×384 experiments leaves their isolated effects unresolved. See the [verified native aggregate](artifacts_archive/v60/evaluations/teacher-native-reference/summary.json) and [R5 sheet](artifacts_archive/v60/evaluations/teacher-native-reference/R5-overview.jpg).

Use the pinned upstream aspect-preserving resize and centered padding at native 864×576, 20 steps, guidance 1.5, and flat-lay garment input matted onto white before the official canvas transform. Compute DWPose on the unmasked person. Ordinary tops use the unmasked RGB condition. Sleeveless targets can use contour erasure when parse and pose show an original sleeve covering a forearm, or the curated test identifies the original garment as outerwear. Apply strict face, hair, and hand protection while compositing. Choose the MLX sampler for the Hybrid experiment when the R5 comparison confirms parity in visible construction and comparable numerical agreement. Keep the remaining final holdouts sealed. The six broader development cases and the preexisting 18 dev garments support a bounded local three- and four-step comparison and a rank-32 gradient-checkpointed LoRA benchmark. Benchmark the current unrolled loss and a variant adding the frozen Teacher's intermediate velocity targets, with matched initialization and training examples. This experimental branch supersedes the earlier proposed alternative-Teacher exploration.

For the local SMD-style comparison, retain the same three-step reconstruction loss and add a velocity regression term. Select one interval per update, evaluate the frozen base Teacher at the midpoint of the student's detached transition and train the student's interval velocity toward the guided target. Query at the same canvas resolution used by the student, with guidance 1.5 and no gradient through the Teacher. The weighted extra MSE is 0.35. The final RGB target is always the cached native 20-step Hybrid render. This probes the on-policy regression component of [Simplified Matching Distillation](https://arxiv.org/abs/2610.18472).

The same-dtype case-50 probe reached 22.59 dB between MLX BF16 and PyTorch BF16, up from 21.92 dB using MLX FP16. The same collapsed hood opening was visible in both MLX runs. Changing precision alone leaves the cross-runtime pixel outlier unresolved. Use PyTorch as the reference for numerical parity and MLX for the bounded Hybrid visual experiment. The Hybrid path imports the pinned resize utilities without initializing the optional human parser. See the [case-50 precision comparison](artifacts_archive/v60/evaluations/teacher-native-reference-bf16-parity/case-50-parity.jpg).

The six wider fixtures yielded 1/6 joint structure passes both raw and composited, with a 131.62-second median. Five passed the framing check. Case 35 recovered its crew neck and both long sleeves. Case 50 recovered the zip hoodie and its open hood, while its cuffs remain outside the image. Case 52 contour erasure included the podium and the resulting floral blouse still has sleeves. Case 56 confirms the original garment has short sleeves and keeps the default maskless path. The result still drapes fabric over the arms. Case 04 still misses the hood and long sleeves. Case 63 restores the jacket down the torso and the wrist coverage, with a changed inner neckline and handheld object. All six final results measure zero face alpha and zero top-edge black pixels. The six-case results support a local experiment with case 35 as the joint-pass training example. They keep the batch labeling and production Teacher gates closed. See the [wider comparison](artifacts_archive/v60/evaluations/hybrid-official-wider/wider-comparison.jpg) and the [gate summary](artifacts_archive/v60/evaluations/hybrid-official-wider/gate-summary.json).

### M5 update and garment switch measurements

The first complete rank-32 unrolled update on the 576×384 canvas took 84.61 s, with a sampled Metal driver peak of 6.29 GiB. A second run with query-blocked attention and fewer synchronizations completed this size in 121.29 s. The three-step 864×576 runs entered attention or checkpoint recomputation and never reached the optimizer. Their partial metrics are archived separately. The dev comparison uses 18 existing development garments and separate training case 35. The development garments and final held-out garments are excluded from the micro-benchmark updates.

The 864×576 rank-32 checkpointed MLX BF16 velocity update completed in 26.04 s with 3.78 GiB peak MLX allocations, a loss of 0.006839 and finite gradient norm of 0.01470. This measures a one-forward velocity update. The 576×384 loss comparison measures complete three-step unrolled updates in PyTorch MPS. Keep the timings under their respective backends and objectives. See the [native MLX receipt](artifacts_archive/v60/evaluations/hybrid-smd-micro/velocity-native-mlx/update-metrics.json).

The matched 18-pair development comparison used identical input and noise hashes. Teacher, four-step and three-step each pass the joint visual structure gate on the same four pairs. Teacher median is 163.35 s, four-step 14.41 s, and three-step 10.60 s. Against the Teacher on the raw ROI, the four-step medians are 24.85 dB PSNR, 0.8661 SSIM and 0.1313 LPIPS. Three-step medians are 23.59 dB, 0.8513 and 0.1568. Four steps have lower LPIPS on 17/18 and higher PSNR on 16/18. The fourth step better preserves fabric and logos on matched inputs. The difficult sleeveless and hooded shapes still require stronger Teacher targets. See the [development comparison](artifacts_archive/v60/evaluations/hybrid-dev18/teacher-student-overview.jpg) and [hash-checked numbers](artifacts_archive/v60/evaluations/hybrid-dev18/teacher-student-summary.json).

The matched MLX velocity probes measured 8.58 s and 2.96 GiB at 576×384, and 26.04 s and 3.78 GiB at 864×576. The separate three-step training comparison ran two optimizer updates per arm, all on approved case 35. Unrolled MPS took 50.37 and 49.53 s. The SMD-style arm took 50.99 and 53.31 s. Both sampled roughly 5.33 GiB driver memory. SMD lowered the median paired LPIPS by 0.000055 compared with the two-update reconstruction baseline. Both arms had higher median LPIPS against the Teacher than the existing three-step adapter (0.1636 and 0.1635 versus 0.1568). The visible crop, hood and sleeve defects persist. Keep the existing adapter with four steps as the quality reference. See the [A/B images](artifacts_archive/v60/evaluations/hybrid-dev18/smd-overview.jpg) and [paired numbers](artifacts_archive/v60/evaluations/hybrid-dev18/smd-paired-summary.json).

On the Chrome 720p replay, direct replay of the browser's exact RGB and pose packet returned in 7.77 s. The original picker took 32.33 s to show the first new garment. The browser waited 11.83 s for server matting and PNG encoding, 3.24 s between opening the new stream and encoding its first frame, and 17.07 s between that packet and the first neural patch. Decoder and paint accounted for 0.50 ms and 14.80 ms. The historical 50–65 s interval was not reproduced in this matched baseline. See the [matched traces](artifacts_archive/v60/evaluations/local-fallback/picker-same-packet-baseline.json).

The guarded studio-photo alpha path reduced upload processing on the same photo to 0.30 s in the isolated Chrome trial, with 0.9927 foreground IoU against the former neural matte. It keeps the full neural matting path for complex backgrounds, removes the previous garment patch on selection and reuses a ready pose worker. This candidate remains isolated. Its first trial reconnected with a ready worker and received no camera packets. The browser frame-clock fallback restored input packets, but the next Chrome run's MLX initial keyframe took 109.14 s and the browser's debug connection then stalled. The five-switch and sustained FPS acceptance measurements are still pending. See the [alpha comparison](artifacts_archive/v60/evaluations/local-fallback/picker-studio-matte-comparison.jpg) and the [first candidate trace](artifacts_archive/v60/evaluations/local-fallback/picker-same-packet-fixed.json).

The 1280×720 half-body replay completed a fresh upload and four cached switches in 15.41, 10.67, 6.81, 6.12 and 8.14 s. All five showed the selected garment with zero stale garment paints. The matched direct replay took 8.37 s and verified the exact RGB and pose conditioning. Upload processing took 0.16 s, and worker reuse reduced the fresh upload's connect-to-first-packet time to 63.5 ms. The 9.12 s steady keyframe median leaves two switches above the one-interval target. The five-switch trace repeated one RGB frame and measured 18.6 neural paints per second in its slowest five seconds. It is valid for switch routing and unsuitable for certifying live camera cadence. The viewport and foreground Chrome reruns timed out before painting the first new garment. Foreground also exhausted the 55 s direct replay budget while the host was using approximately 51 GiB of swap. The v43 loopback service on 8768/8769 remains healthy. Retain the candidate patch for a fresh test before cutover. See the [five-switch trace](artifacts_archive/v60/evaluations/local-fallback/picker-halfbody-verified.json), the [foreground trace](artifacts_archive/v60/evaluations/local-fallback/picker-chrome-foreground.json) and the [staged frontend patch](artifacts_archive/v60/evaluations/local-fallback/picker-candidate.patch).

Glance's synthetic upperwear audit reviewed a fixed 100 pairs (50 per subset) across ten evenly spaced source bands. Eighty-six had no obvious pairing defects or audit flags at sheet scale. Three had clear sleeve-length changes. Other rows need checks for a missing side tie, pattern details, brand marks or hand occlusion. The published CC BY 4.0 card describes FLUX.1 Dev and third-party catalog metadata. Keep this source outside the training manifest while checking the source licensing and model-training use, and keep it separate from the authentic-person dataset. See the [100-pair audit](artifacts_archive/v60/evaluations/glanceai-tops-audit/visual-audit.json), the [dataset card](https://huggingface.co/datasets/glanceai/VTON-Synthetic-Pairs) and [FLUX.1 Dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md).

## M5 multi-garment milestone and training roadmap

1. Serve one FASHN process on the 24 GiB M5. Bound the MLX cache and release the unused gallery matting or evaluation models before timing. Integrate the picker candidate and Hybrid conditioning. Test five foreground Chrome switches at 1280×720 using one fresh upload and four catalog selections. Require zero stale paints, every cached switch within 9 s and at least 24 measured display FPS. Roll back to the preserved v43 loopback setup after a failed gate. Record actual unique camera frames, keyframe time, and process memory.
2. Review six real conditions before starting labels. Probe narrow and widened ROIs for 04 and 07. Probe sleeveless 52, 56, dev-04 and dev-05 with arm-aware keepout and a source-aware contour condition. Review straps, shoulder detail, cuff residue, polo collar, hood shape and lower ROI continuity against the flat-lay and source image. These existing development samples are evaluation fixtures. Batch labeling requires convincing garment structure on the repaired path.
3. Select 96–120 attempts across the nine approved categories from the active training catalog, excluding the 18 development garments, the 44 sealed garments, duplicate person jobs and evaluation photos. Weight print and graphics, button shirts and polos, hoodies, stripes or plaids, and accepted sleeveless conditions. Require at least 80 accepted native 864×576 20-step targets with automated integrity and independent visual review.
4. Pause the loopback model while measuring or training. Warm-start from Step-1250 and run 400–600 BF16 rank-32 MLX updates with one native update per four and the other three at 576×384. Use warmup, cosine LR, EMA, block checkpointing, frozen Teacher velocity and garment/print perceptual and edge supervision. Save state and run the exact 18-pair dev evaluation every 100 updates. The 8.58 s and 26.04 s receipts time one velocity update per shape. The full profiled objective determines the actual training ETA.
5. Promotion requires three-step dev LPIPS no greater than 0.135, improved garment ΔE and visible structure against Step-1250, preserved three-step latency and zero visual regression. Only then open the 44 garment holdout for the first blind check. Restore the verified service after training and publish the winning checkpoint and permitted receipts if the release gates pass. The 18 dev garments remain excluded from training. The two-update, one-case SMD trial is a feasibility result.

All phases use M5 and CPU. Private WeChat recordings and derived frames stay local, outside releases and Git.

### Measured foreground cutover on 2026-12-08

The 1280×720 moving Flow replay used foreground Chrome at the normal 8768 and 8769 ports and a single local MLX FASHN process. Three-step Step-1250 uses the 576×384 Hybrid Official condition, a cropped person ROI and a 512 MiB MLX cache limit. The first upload painted after 7.40 s. Four cached switches took 4.87, 4.74, 5.81 and 5.17 s. All five recorded zero stale garment paints. The identical RGB and pose packet took 4.29 s through the direct engine. The first camera keyframe took 11.24 s and the median steady keyframe interval was 7.06 s. Display averaged 29.63 FPS with a 28.8 FPS minimum five-second window. Effective neural paints averaged 22.93 FPS with an 18.6 FPS minimum five-second window. MLX allocations peaked at 2.51 GiB for the trial. The five-switch display gate passed. Preserve the v43 rollback profile. See the [foreground five-switch receipt](artifacts_archive/v60/evaluations/m5-milestone/foreground-five-switches.json).

### Targeted Teacher gate and training status

The M5 rendered ten native 864×576 Teacher outputs across the six pinned cases with the same seeds. Model time ranged from 119.75 to 179.76 s per image with a 141.88 s median. All ten composites measured zero face alpha and zero top-edge black wedges. Targeted sleeve erasure improved the two visible-shoulder cases 56 and dev-05. Case 52 needed the original Open Images frame and a lectern keepout to protect the blue fabric below the subject. The floral thin straps still failed and the retained-old-clothes metric was 53.01%. Dev-04 retained a high neckline on a strapless reference after the collar and sleeve contour edit. The native Flow frame for 04 restored valid half-body framing. The Teacher still produced short sleeves and a stand collar for the hoodie. The tighter torso window in 07 recovered the polo placket and chest print with 0.56% measured original-clothes retention. A gray cloth patch remained over the forearm. The six-case visual gate failed. [Per-case review](artifacts_archive/v60/evaluations/m5-milestone/hard-probe-decision.json) · [Initial comparison](artifacts_archive/v60/evaluations/m5-milestone/hard-shape/hard-shape-comparison.jpg) · [Original-context comparison](artifacts_archive/v60/evaluations/m5-milestone/hard-context-retry/hard-shape-comparison.jpg) · [Polo comparison](artifacts_archive/v60/evaluations/m5-milestone/hard-polo-context/hard-shape-comparison.jpg)

The CPU curation produced 120 candidate pairs over nine categories and 112 licensed portrait source groups. It removes the replicated margins of the archived photos before scoring shoulder and elbow context. Source groups, parent checksums and perceptual hashes are compared to the evaluation partition. The 18 dev garments and 44 final holdouts are excluded. [Candidate summary](artifacts_archive/v60/evaluations/m5-milestone/curated-train/candidate-summary.json)

The local labeling and training entry points can resume once the Teacher condition passes. The trainer uses the recorded 20-step Teacher's three exact student-schedule intervals as velocity targets, applies masked garment LPIPS and edge terms to the final interval, and saves rank-32 EMA and AdamW state every 100 updates. The CPU check verified finite image gradients and AlexNet LPIPS agreement within 0.000000015 of the existing PyTorch implementation. It also verified trajectory sampling, variance-normalized downsampling, cosine warmup and AdamW state serialization. The full model optimizer run is pending accepted Teacher labels. This milestone generated zero bulk labels and ran zero training updates. The Step-1250 serving profile was restored after the probes, and the 44 final garments stayed sealed.

After restarting the same loopback profile, a foreground Chrome 720p replay produced a fresh MLX keyframe 10.53 s after garment upload selection with zero stale paints. The health endpoint reported the warmed local MLX backend with the original Step-1250 SHA-256. [Restored Chrome receipt](artifacts_archive/v60/evaluations/m5-milestone/restore-chrome-keyframe.json) · [Restored health](artifacts_archive/v60/evaluations/m5-milestone/restore-health.json)

## M5 tops-only overnight run authorized 2026-12-08

Sample-level QC governs acceptance. The six-case research probe informs the selection and mask rules. Select 84 disjoint pairs over eight tops categories from the staged 120 garments and the verified portrait pool. Keep ordinary tanks and vests with arm-aware erasure. Sleeved garments use the maskless Hybrid condition. Preserve the original provenance and reject strapless evening dresses, thin-strap lingerie, and portraits with major podium or prop occlusion. Replace visibly unsuitable unrendered portraits with audited waist-up inputs. The approved training count is 50, with a target of at least 55. Archive rejected reasons per pair without interrupting the queue.

Teacher uses the pinned Base FASHN on M5 MLX FP16 at native 864×576, 20 steps and guidance 1.5. A candidate passes on its own identity, padding, old-cloth and structural checks. Where segmentation is ambiguous, inspect the source, raw render and composite before accepting. Preserve finite trajectories even when QC rejects an image, with trajectory use restricted to the accepted manifest. Chest and sleeve context stay visible in the waist-up window.

The active run is `artifacts_archive/v60/m5-tops-overnight-20261208/`. Run 400 rank-32 BF16 updates from Step-1250, three fast 576×384 updates per native 864×576 update. EMA and optimizer state are verified every 100 updates. Evaluate the same 18 development pairs at both sizes after each checkpoint. The cached native Step-1250 rerun measured median LPIPS 0.15677, median garment ΔE00 7.405, and model median 10.60 s. Pair-level perceptual fidelity and visual regressions drive promotion. Only a visually verified development winner opens 20 held-out garments, leaving 24 sealed. Repeat the moving 720p foreground switch test after starting both loopback ports. Record the actual serving adapter and archive the exact score curves and sheets regardless of promotion. Cloud GPU and external OAuth remain out of scope. Private WeChat captures and derivatives stay local.

### 凌晨收尾实测

84 对都完成了原生 864×576、20 步渲染和逐对复核。合格 25 对（29.8%），拒绝 59 对。合格样本按类别为 连帽衫 2、外套 2、针织 2、长袖 4、Polo 4、衬衫 6、背心 1、T 恤 4。拒绝记录中，41 对出现旧衣残留，19 对出现手部、配件或场景变形，13 对领口失真，各原因可以重叠。前三个未保存蒸馏轨迹的样本保留图像和质检回执，归入拒绝。按 50 对的训练下限，本轮优化器更新为 0。保留 Step-1250 和已复算的 dev-18 原生 LPIPS 中位数 0.15677。44 件最终留出服饰保持封存。训练素材按八类上衣分包，每个压缩包都可独立解开，样本和文件 SHA-256 由归档清单索引。 [Teacher 汇总](artifacts_archive/v60/m5-tops-overnight-20261208/teacher-summary.json) · [归档清单](artifacts_archive/v60/m5-tops-overnight-20261208/MANIFEST.json)

两个本机端口恢复后，使用 M5 MLX 与同一段 1280×720 前台 Chrome 回放复测。首张有效关键帧用时 8.69 秒，稳态关键帧间隔中位数 5.76 秒。连续五次选衣到上屏耗时 7.13、5.24、4.85、4.77、5.54 秒，含一次上传和四次缓存换衣，旧衣帧 0。显示平均 29.58 FPS、最慢五秒 28.6 FPS。有效试衣更新平均 24.61 FPS、最慢五秒 20.4 FPS，低于 24 FPS 门槛。 [Chrome 实测](artifacts_archive/v60/m5-tops-overnight-20261208/release/step1250-chrome-five-switches.json)

### 原始画布复核与下摆补标

复核原拒绝集中领口、袖型、轮廓和细节均通过的 21 对。核对原始 ROI 中的服装、人物和场景，并校验原始图、两个尺寸的条件、原生轨迹和回执。重收 train-038、train-045、train-054、train-077。train-002 的原始衣片保留为证据，该回执缺少轨迹和快速尺寸条件。原始图中出现场景重绘、旧衣残留或物体变形的样本仍拒绝。

Hybrid 默认覆盖下摆，可靠髋点下给推理 ROI 留 0.50 倍肩宽，训练腰上取景留 0.55 倍，编辑区域在髋点后保留 0.42 倍肩宽的余量。原有脸、手、头发保护继续生效。固定 dev-18 指标使用原参考构图，另做下摆设置的同图同种子对照。旧档案由 SHA-256 引用，新渲染单独归档。

补标的九对中有七对通过。用 36 对审核通过的样本从 Step-1250 继续 400 次 MLX BF16 rank-32 更新，快画布与原生画布占比为 75% 和 25%。原生 dev-18 比较三步起点 LPIPS 0.15677、衣料 ΔE00 7.405 和四步参考 LPIPS 0.13131。只有两项优于三步起点且通过视觉复核，才打开 20 件盲测服饰。

### 36 对本机蒸馏结果

400 次更新中，300 次为 576×384，100 次为 864×576。两种尺寸的更新中位数分别为 6.15 秒和 19.45 秒，MLX 峰值 4.24 GiB，优化器测量累计 65.1 分钟。

| 权重 | 原生 LPIPS | 原生 ΔE00 | 快速尺寸 LPIPS | 快速尺寸 ΔE00 |
|---|---:|---:|---:|---:|
| Step-1250 三步 | 0.15677 | 7.405 | 0.38636 | 7.341 |
| Step-1250 四步参考 | 0.13131 | 7.833 | — | — |
| 100 步 EMA | 0.18017 | 7.572 | 0.36429 | 7.282 |
| 200 步 EMA | 0.18922 | 7.345 | 0.33937 | 7.318 |
| 300 步 EMA | 0.19204 | 6.926 | 0.32933 | 7.349 |
| 400 步 EMA | 0.19214 | 6.843 | 0.32745 | 7.475 |

原生 LPIPS 最低的候选为 100 步，LPIPS 0.18017、ΔE00 7.572。本机加载 Step-1250，打开 0 件最终留出服饰，剩余 44 件封存。 [训练曲线](artifacts_archive/v60/m5-tops-reclaim-20261209/loss-curves.png) · [dev-18 评测](artifacts_archive/v60/m5-tops-reclaim-20261209/dev-comparison.json)

保留下摆的取景使 dev-05/11/16 的 ROI 到达原图底边，三张原来的紫色横条均消失。dev-05 仍有原始生成中的衣料与手臂变形。train-002 的旧衣残留指标从 15.88% 降到 5.09%，下摆仍有白色和深色碎片。四张脸部 alpha 均为 0。 [下摆对照](artifacts_archive/v60/m5-tops-reclaim-20261209/hem-check/hem-regression.jpg)

前台 Chrome 720p 回放五次换衣共 0 张旧衣帧，上传选衣到上屏 5.42 秒，四次缓存换衣 4.15–4.65 秒。首帧 5.94 秒。显示均值 29.75 FPS、最慢五秒 29.2 FPS。神经更新最慢五秒 20.6 FPS。 [Chrome 实测](artifacts_archive/v60/m5-tops-reclaim-20261209/release/step1250-chrome-five-switches.json)

### M5 双尺寸适配器验证

固定原生 864×576 使用 Step-1250 和 RoPE 1.0。本机独立端口实际预热并核对了原生画布、权重 SHA-256 和 RoPE。快速画布候选单独审核。历史 MLX 快速评测实际使用 RoPE 1.0，因此使用当前保留下摆的 ROI 和 RoPE 1.5 重跑了 18 对。300 步 LPIPS 0.32742、ΔE00 6.739。400 步 LPIPS 0.32615、ΔE00 6.687，视觉相近且 dev-12 手肘边界略干净，选它进入盲测。 [开发集对照](artifacts_archive/v60/evaluations/dual-adapters/dev-compare-2.jpg)

锁定 20 对 CC-BY-2.0 来源人物与未见服饰，重复使用相同取景、商品图和随机种子，另外 24 件服饰封存。400 步在匿名视觉对照中优于当前 Step-1250 15 对、落后 1 对、持平 4 对，两组脸部 alpha 均为零。盲测 LPIPS 以商品图衣片为参考，开发集 LPIPS 的参考是 Teacher 渲染。 [匿名视觉对照](artifacts_archive/v60/evaluations/dual-adapters/blind/visual-1.jpg) · [逐对记录](artifacts_archive/v60/evaluations/dual-adapters/blind/visual-review.json)

| 576×384 盲测配置 | 衣料 LPIPS 中位数 |
|---|---:|
| 切换前 Step-1250，RoPE 1.0 | 0.57804 |
| Update-400，RoPE 1.5 | 0.59310 |
| Step-1250，RoPE 1.5 对照 | 0.60862 |
| Update-400，RoPE 1.0 诊断 | 0.58698 |

400 步在匹配 RoPE 1.5 的配对中改善了衣片距离，仍高于实际线上 Step-1250 的数值。1.0 诊断复用已揭盲的同一批样本，衣料 LPIPS 也高于线上基线。初次自动评审按这项数值保留了 Step-1250。后续人工签核的依据见下节。 [盲测指标](artifacts_archive/v60/evaluations/dual-adapters/blind/paired-metrics.json) · [位置网格诊断](artifacts_archive/v60/evaluations/dual-adapters/diagnostic-rope-1/paired-metrics.json) · [原生启动验证](artifacts_archive/v60/evaluations/dual-adapters/native-smoke.json)

#### Update-400 人工签核与上线

用户根据 20 对匿名视觉比对的 15 胜、1 负、4 平和零脸部覆盖批准 400 步。直接拿平铺商品图与穿着衣片计算 LPIPS，缺少位置与遮挡对齐，可能把画在餐桌或头盔上的衣料当作保真。blind-04 保护了餐盘与餐桌，但衣料 LPIPS 从 0.56506 升到 0.67101。blind-06 消除了两道假腰线，视觉与衣料 LPIPS 同向改善，0.55646 降到 0.50164。因此相对旧线上配置的未对齐衣料 LPIPS 仍保留为诊断，发布由此次人工视觉签核放行。同一组 18 件开发服饰及 Teacher 参考上的原始画面 LPIPS 从 0.38636 降至 0.32615，下降 15.6%。该前后比较包含 RoPE 和下摆取景的变化。两边都用 RoPE 1.5 的盲测中，衣料 LPIPS 从 0.60862 降至 0.59310。 24 件留出服饰继续封存。 [视觉复核](artifacts_archive/v60/evaluations/dual-adapters/blind/visual-review.json) · [签核记录](artifacts_archive/v60/evaluations/dual-adapters/manual-promotion.json)

默认快速模式在 576×384、RoPE 1.5 下加载 Update-400 EMA，权重 SHA-256 为 `f136a2933590b2c070cea50e6b3f4fd0567665d6a8a3b60a0067319eb6866a29`。本机使用三步 MLX，缓存上限 512 MiB，Hybrid 保留下摆取景。只重启 8769，原生与回滚保留 Step-1250 和 RoPE 1.0。 [运行回执](artifacts_archive/v60/evaluations/dual-adapters/release/runtime.json)

前台 Chrome 720p 回放中，首个神经关键帧 6.77 秒，稳态关键帧间隔中位 8.04 秒。一次上传换衣 5.67 秒，四次样衣库切换 5.72–8.54 秒，旧衣帧 0。显示平均 29.13 FPS，最慢五秒 27.8 FPS。有效试衣更新平均 24.19 FPS，最慢五秒 21.6 FPS。 [Chrome 实测](artifacts_archive/v60/evaluations/dual-adapters/release/candidate-chrome-five-switches.json)

## V6.1 本机实时性验证

### 基线拆解

Update-400 的微剖析中位数包括样衣画布 121 ms、嵌入 9.5 ms、缓存未命中 554 ms、命中 54 ms、YOLO 820 ms、DWPose 196 ms、灰掩码 11 ms、三步 Euler 5.10 秒、生成图分割 58 ms 和合成 263 ms。关键帧期间光流帧间距 p95 为 147.6 ms，最大 407.2 ms。事件循环心跳 p95 为 35.6 ms。[阶段计时](artifacts_archive/v60/evaluations/v61-speed/baseline-profile.json)

### 单模型进程、姿态与画质

:8769 托管独占的 MLX 子进程。循环负责 WebSocket、语义解析和 DIS 光流。子进程通过本地 Pipe 接收图像和姿态，处理换衣取消，并随服务退出回收。启动可预编码目录首屏已授权样衣。内存 LRU 和磁盘缓存分别限制为 8 和 32 条。CoreML 与 ROI 快速路径保持可选。

权重预转置加编译的平均配对 ΔLPIPS 为 0.00035，最高 0.00386。单独预转置与编译在 18/18 张上的输出 PNG 逐字节一致。DWPose 直通平均 ΔLPIPS 0.02317，高于 0.003，继续使用 YOLO。纯姿态回放的 YOLO＋CPU、ROI＋CPU、ROI＋CoreML 中位耗时分别为 395、80、87 ms。CoreML 执行 1 个分区，CPU 执行 223 个节点事件。样衣 token 裁剪平均 ΔLPIPS 0.03083，高于 0.008，第 2、4、6 张有下摆或裤腰误改。INT8 的平均 ΔLPIPS 为 0.00124，最高 0.00730，服饰参考色差均值增量为 +0.0022，峰值 MLX 内存为 1.71 GiB，相对 FP16 基线 2.56 GiB。默认保持 FP16，INT8 保留为实验开关。 Dev-18 均为脸部 alpha 0。判定使用配对 LPIPS 的 18 张平均，同时保留每张结果及并排图。[编译并排图](artifacts_archive/v60/evaluations/v61-speed/dev-quality/layout-compile/dev-13-18.jpg) · [Token 裁剪反例](artifacts_archive/v60/evaluations/v61-speed/dev-quality/prune/dev-01-06.jpg) · [INT8 并排图](artifacts_archive/v60/evaluations/v61-speed/dev-quality/int8/dev-13-18.jpg)

### 前台 Chrome 五次换衣

| 前台 Chrome 720p | 首关键帧 | 上传换衣 | 4 次样衣库切换 | 显示平均 / 最慢 5s | 有效更新平均 / 最慢 5s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 已上线 Update-400 | 6.77s | 5.67s | 5.72–8.54s | 29.13 / 27.8 FPS | 24.19 / 21.6 FPS |
| FP16 预转置与编译 · 每 4 block | 7.94s | 6.79s | 5.18–9.37s | 29.15 / 27.4 FPS | 23.83 / 20.6 FPS |
| FP16 预转置与编译 · 每 2 block | 10.56s | 5.74s | 4.82–11.57s | 29.35 / 28.8 FPS | 23.23 / 11.8 FPS |
| INT8 · 每 4 block | 6.16s | 6.37s | 4.32–6.99s | 29.59 / 28.4 FPS | 23.53 / 14.8 FPS |

三次 V6.1 回放均在前台 Chrome 播放同一段 1280×720 Flow 素材，旧衣帧 0，生成关键帧脸部 alpha 0。系统换出最高 2.02 GiB，无法据此确认低内存压力下的加速幅度。有效更新最慢五秒至少 24.0 FPS 和换衣 2.5–3.8 秒的联合目标未通过。:8768 和 :8769 已恢复正式 Update-400 配置，V6.1 保留为本机实验。24 件留出服饰图像继续封存。所有测试使用本机 M5 和 CPU。[逐轮数据与进程回执](artifacts_archive/v60/evaluations/v61-speed/release-decision.json)

## V6.1.1 追帧链路与 YOLOX 验证

- NativeParseSession 在解析线程预计算脸、背景和肤色保护，实时线程仅对齐两个保护通道。交接旧帧使用仿射，新帧保留双向 DIS。残差采样限制在衣片区域。双缓冲队列淘汰等待过时的帧并回送客户端确认。
- 单个 MLX 子进程通过共享内存交换 RGB、解析图和裁剪后的 FP32 衣片。最终回放采样的 Pipe 内联数组为 56.8 KiB，桥接额外耗时 4.8 ms，输入和衣片共 2.81 MiB 通过共享内存。四个实验子进程均已回收。
- YOLOX 固定使用 1×3×640×640 输入和原上游后处理。CPU 两线程、CPU 四线程、CoreML ANE 和 CoreML GPU 的中位数 / p95 分别是 316 / 407、269 / 317、308 / 433、63 / 87 ms。CoreML GPU 在 dev-18 上最大框坐标差 0.000252 像素，检测单项平均配对 LPIPS 0.0000106。RTM-Pose 继续用 CPU，ROI 直通和样衣 token 裁剪均关闭。[检测回执](artifacts_archive/v60/evaluations/v611-speed/yolox-providers.json)
- INT8、预转置、编译和每 8 个 block 协作让出的同种子 dev-18 平均配对 LPIPS 为 0.001251，最高 0.007299，身份保护 alpha 为 0。纯 MMDiT 中位耗时 6.23 秒，检测单项 FP16 对照为 3.43 秒。这两轮的系统换出约为 2.40 和 1.38 GiB，耗时包含不同程度的主机换页影响。[组合回执](artifacts_archive/v60/evaluations/v611-speed/int8-combined-gpu.json) · [并排图](artifacts_archive/v60/evaluations/v611-speed/dev-quality/int8-combined-gpu/dev-13-18.jpg)

| 前台 Chrome 720p | 首关键帧 | 上传 | 样衣库切换 | 显示平均 / 最慢 5s | 有效平均 / 最慢 5s | 最长断档 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正式 Update-400 | 6.77s | 5.67s | 5.72–8.54s | 29.13 / 27.8 | 24.19 / 21.6 | 224 ms |
| 每 8 个 block，单帧队列 | 5.48s | 6.16s | 5.04–7.93s | 29.66 / 29.2 | 17.16 / 10.6 | 550 ms |
| 每 8 个 block，单帧队列＋输入零拷贝 | 5.49s | 4.84s | 4.25–4.84s | 29.70 / 28.8 | 19.09 / 9.4 | 657 ms |
| 每 8 个 block，双缓冲 | 6.76s | 5.05s | 4.19–4.68s | 29.57 / 28.6 | 19.34 / 12.8 | 392 ms |
| 每 4 个 block，双缓冲＋双向共享内存 | 5.47s | 3.73s | 4.07–7.93s | 29.14 / 26.8 | 18.18 / 10.2 | 791 ms |

双缓冲的每 8 个 block 回放中，仿射与残差追帧、遮挡保护、像素编码三段 p95 分别为 41.7、36.8、19.8 ms。相同公开 Flow 输入、禁用扩散和浏览器的 90 帧 CPU 对照中有 54 帧具备可用上半身姿态。旧版和新版追帧总 p95 分别为 10.3 和 8.1 ms。对照回放使用合成关键帧，并保持相同的运动输入。正式服务恢复 Update-400，24 件留出服饰图片继续封存。[追帧对照](artifacts_archive/v60/evaluations/v611-speed/cpu-tracking-control.json) · [完整发布判定](artifacts_archive/v60/evaluations/v611-speed/release-decision.json)

## V6.1.2 流控与首帧入队验证

浏览器与服务端都使用六帧窗口。服务端按序处理输入，移除主动淘汰回包。浏览器最多缓存四张待绘补丁，新鲜度窗口为 240 ms。屏幕绘制和有效试衣更新分别计数。保护图保留 15 Hz 原生解析快照，运动时仅对服装区域采样。缓存以来源、随机摄像会话和分辨率隔离，热启动有效期 0.6 秒。无可用快照时，首次收到画面会先完成 CPU 解析，再用同一帧排队生成。

dev-18 锁定同一 Update-400 权重、原 YOLOX 检测框和 CoreML GPU。Eager INT8、预转置、禁用编译的三步 MMDiT 中位数为 3.315 秒，V6.1.1 编译组合实测为 6.23 秒。新一轮平均配对 LPIPS 为 0.001251，最大 0.007299，face_alpha 为 0。Eager 回合的整体换页快照未保存，逐图耗时和画质证据已归档。[dev-18 指标](artifacts_archive/v60/evaluations/v612-speed/int8-eager-gpu.json) · [并排图](artifacts_archive/v60/evaluations/v612-speed/dev-quality/dev-13-18.jpg)

| 前台 Chrome 720p | 首个关键帧 | 上传换衣 | 样衣库换衣 | 显示平均 / 最慢 5 秒 | 有效平均 / 最慢 5 秒 | 最长断档 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正式 Update-400 FP16 | 6.77 s | 5.67 s | 5.72–8.54 s | 29.13 / 27.8 | 24.19 / 21.6 | 224 ms |
| 单进程 · 4 blocks | 7.13 s | 5.19 s | 4.00–17.42 s | 29.54 / 28.4 | 21.86 / 17.0 | 431 ms |
| 单进程 · 2 blocks | 6.07 s | 6.52 s | 4.44–6.67 s | 29.71 / 28.6 | 25.43 / 21.8 | 224 ms |
| 共享内存子进程 · 4 blocks | 15.86 s | 8.77 s | 5.04–15.22 s | 29.76 / 28.8 | 24.21 / 17.2 | 334 ms |
| 单进程 · 2 blocks＋解析 Utility | 15.58 s | 4.72 s | 4.77–8.53 s | 29.84 / 29.2 | 24.38 / 19.6 | 249 ms |

20 次换衣中，20 次直接用该连接的首帧入队。热启动 socket-to-queue 的中位数为 56.2 ms，范围 19.0–106.7 ms。冷启动范围为 170.5–251.1 ms。所有候选的浏览器主动淘汰计数为 0。正式入口保留 Update-400 FP16。 所有测试使用本机 M5 和 CPU，24 件留出服饰图片继续封存。[完整指标和进程回执](artifacts_archive/v60/evaluations/v612-speed/release-decision.json)

恢复 FP16 后另做一次前台上传冒烟，实际 18.24 秒，旧衣帧 0、脸部 alpha 0。表中的正式 Update-400 数字来自历史发布验收。[恢复后冒烟](artifacts_archive/v60/evaluations/v612-speed/fp16-restore-smoke.json)

## V6.1.3 单进程双线程追帧

一次关键帧转换将 576×320 实时预乘 RGBA 缓冲由 2,949,120 字节降至 737,280 字节，反预乘使用 64 KiB 查找表。仿射和重映射沿用 8 位 RGBA，并从衣片支持框内保留的 16 位覆盖率补回 alpha，避免半透明边缘两次取整放大误差。附加覆盖率缓冲在 576×320 上最多为 368,640 字节，合计上限为原浮点 RGBA 的 37.5%。dev-18 三种平移与不透明度对照的最大可见误差为 2 级，最低 PSNR 为 60.75 dB。CPU 光流与保护掩码在两个 USER_INITIATED 线程上处理，线程各自持有 DIS 实例。WebSocket 协程按输入顺序推进姿态、提交关键帧、固定淡入快照，再按帧序发送补丁。关键帧刷新时残余光流采用单向 DIS，继续限制采样幅度和局部梯度。浏览器在途窗口为 5，绘制补丁窗口为 320 ms。

姿态快照同来源、同摄像会话、同分辨率复用上限为 2.5 秒。候选以 128 MiB MLX 缓存上限、Eager INT8、权重预转置、CoreML GPU YOLOX 和 1 ms 协作睡眠运行，原 YOLOX 检测框、`preserve_hem=True`、Update-400 权重和 RoPE 1.5 一并保留。BiRefNet 会话原已按需创建并在调用后释放，候选将复杂背景抠图限制为串行单线程。样衣缓存沿用已有磁盘编码。

### 前台 Chrome 720p 结果

| 前台 Chrome 720p | 首帧秒 | 上传秒 | 样衣库 | 显示平均 / 最慢 5 秒 | 有效平均 / 最慢 5 秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 历史正式 Update-400 FP16 | 6.77 | 5.67 | 5.72–8.54 s | 29.13 / 27.8 | 24.19 / 21.6 |
| V6.1.2 单进程 2 blocks | 6.07 | 6.52 | 4.44–6.67 s | 29.71 / 28.6 | 25.43 / 21.8 |
| single-yield2 | 6.93 | 4.25 | 5.06–14.11 s | 29.88 / 29.4 | 27.61 / 22.0 |
| single-yield3 | 7.20 | 6.22 | 4.39–4.75 s | 29.65 / 28.2 | 26.95 / 20.0 |
| single-yield4 | 7.61 | 4.38 | 4.25–4.68 s | 29.85 / 29.0 | 28.54 / 25.8 |
| live-yield4 | 6.11 | 5.38 | 4.48–11.04 s | 29.70 / 28.8 | 23.35 / 18.0 |

复验后正式快速模式继续使用 Update-400 FP16。通过 `--v613-test` 可以复现单进程、4 blocks 候选。 上线复验五次耗时依次为 5.38、4.48、11.04、10.24、8.38 秒。与历史正式配置对应操作相比，每次改善 -5.32 至 +2.23 秒。3.80 秒绝对目标仍未全数达到。

所有回合合计 20 次换衣，旧衣帧 0、脸部 alpha 峰值 0、主动淘汰帧 0，20/20 次复用摄像会话解析快照。single-yield4 的追帧计算和服务端回包 p95 分别为 90.1 ms 和 229.1 ms，上一轮单进程 2 blocks 分别为 87.8 ms 和 286.5 ms。

dev-18 的 Eager INT8 平均配对 LPIPS 为 0.001251，三步 MMDiT 中位数 3.28 秒。8 位 RGBA 加裁剪覆盖率的像素对照最低 PSNR 60.75 dB、最大误差 2 级。纯 8 位试验出现 1 张样本的 3 级峰值。 使用本机 M5 和前台 Chrome 的公开 Flow 720p 摄像流回放，24 件留出服饰继续封存。41 项单元测试通过。 [完整验收](artifacts_archive/v60/evaluations/v613-speed/release-decision.json) · [像素核验](artifacts_archive/v60/evaluations/v613-speed/tracking-coverage16-parity.json)

4 blocks 初筛五次换衣均比历史正式配置快 1.29–3.86 秒，有效更新最慢五秒达到 25.8 FPS。补齐像素门禁后，正式入口复验的有效更新最慢五秒为 18.0 FPS，追帧 p95 117.7 ms，回包 p95 253.0 ms。三次慢切换的模型采样分别耗时 9.96、8.26 和 7.34 秒，首帧入队分别为 84、61 和 35 ms。最终回合的系统换出为 0.65 GiB，MLX 稳态活跃内存约 1.00 GiB、峰值 1.68 GiB。两轮对照记录了长尾出现的位置，无法单独归因到覆盖率补偿、系统换页或 GPU 调度。
