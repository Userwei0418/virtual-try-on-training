## Track 2 — V5.0 `FASHN 1.5 Fast-LoRA` Model Upgrade (Background Execution Without Disrupting `:8768` / `:8769`)

Keep the live V4.3 service (`:8768` / `:8769` + its Colab inference worker) running uninterrupted while training V5.0 on a separate cloud GPU (`Colab L4/A100` preferred; fall back to additional `Colab T4` + `Kaggle dual-T4` quota for parallel Stage 1 Teacher shards):

1. **Hard Constraints**:
   - **100% Permissive Commercial Licenses**: `FASHN VTON v1.5` (`Apache-2.0`, `BASE_SHA256 = d6cd38286885bc29fa487ea9383f80ffeb95862e7747c630d42c5d3c05bdd35a`), `DWpose` (`Apache-2.0`), MediaPipe `selfie_multiclass_256x256.tflite` (`Apache-2.0`). Zero `CC-BY-NC` datasets (`VITON-HD`, `DressCode`, `CatVTON`) and zero NVIDIA non-commercial `fashn-human-parser` SegFormer weights.
   - **Strict Test Isolation & Privacy**: Isolate the 6 blind static poses, 96-frame Flow test video, 2 real `1280x720` close-ups (`normal_indoor_shirt`, `wide_outerwear`), and user's private WeChat clip (`9cbd03bc...mp4`, never pushed to GitHub).
   - **Zero-Loss Provenance**: Archive 100% of `artifacts_archive/v50/{datasets, rejected_qc, notebooks, checkpoints, training_logs, evaluations}` to private GitHub LFS `Userwei0418/virtual-try-on-training` with SHA-256 readback verification.

2. **Pillar 1 — True Webcam-Domain `16:9` `(z_0, x_1)` Exact Reflow Dataset (`>= 1,050` Train + `>= 60` Held-Out Val Pairs at `(432, 768)`, `0%` CG)**:
   - Native `16:9` patch-12 canvas `WEBCAM_NATIVE = (432, 768)` (`36 x 64 = 2,304` image tokens: `-33.3%` image tokens vs `864x576` while boosting horizontal torso resolution `+33.3%` from `576 px` to `768 px` with zero top/bottom replicate-padding waste).
   - **Pre-crop into `(432, 768)` BEFORE 20-step Teacher generation** (fixing the broken post-hoc `DeterministicPairs.closeup()` noise coupling from `distill_fashn_lora.py:137-151`):
     - **40% (`~420+`) Desk & Chin-Only `16:9` Close-Ups** (`chin_only_window` + tight `choose_window` with offscreen hips).
     - **35% (`~370+`) Bulky Long-Sleeve Sweaters, Color-Block Crew-Necks, Hoodies/Jackets & Raised/Crossed Arms** (oversampling raised-elbow/wrist poses `points[13:17]`, plus pre-Teacher `add_bulk` sleeve/collar corruption on up to `25%` of short-sleeve real sources so 20-step `teacher.png` supervises complete long-sleeve/collar erasure).
     - **25% (`~260+`) Rescued Google Flow Real-Motion `16:9` Frames** (torso lean, stand-up, turn, arm-cross reframed cleanly to `(432, 768)`).
   - Run 20-step base `FASHN VTON v1.5` (`guidance = 1.5`) with deterministic `(432, 768)` `pack_noise([seed], (432, 768), ...)` (`NOISE_VERSION = "torch_cpu_float32_nchw_per_sample_v1"`), save `teacher.png`, `fashn_pose.png`, `pose33.npy`, `fabric.png`, `logo.png`, `erase.png`, and filter via `teacher_clothing_qc` (archiving rejected samples to `artifacts_archive/v50/rejected_qc/`).

3. **Pillar 2 — White-Background Garment Token Pruning & Exact 2D RoPE Ordering (`-56%` Tokens, `-81%` Self-Attention FLOPs)**:
   - Embed `dist/assets/field-tee-photo.png` once on `GARMENT_SHAPE = (576, 384)` (`48 x 32 = 1,536` patches), compute `12x12` max-pooled foreground mask (`alpha > 0` or RGB `< 250`) dilated by a `3x3` patch kernel (`1`-patch safety halo), and keep sorted `active_idx` (`L_g ~ 650-780` active cloth tokens) for both `garment_tokens` and `g_ids_active`.
   - **Mandatory RoPE Ordering Invariant**: Because `.cache/fashn-src/src/fashn_vton/tryon_mmdit.py:163` (`q = torch.cat((txt_q, img_q), dim=2)`) and `training/fashn_v15.py:199` (`combined = torch.cat((garments, img), 1)`) place `garments` (`txt`) FIRST (`0 : L_g`) and `img` SECOND (`L_g : L_g + L_x`), `both_positions` MUST concatenate `g_position` FIRST and `x_position` SECOND:
     `self.both_positions = torch.cat((self.g_position, self.x_position), dim=2)`
   - Preflight gate: assert 20-step zero-LoRA `FashnV15(shape=(432, 768), garment_shape=(576, 384), prune_garment_bg=True)` matches unpruned `garment_shape=(576, 384)` at **`PSNR >= 34 dB`** before starting distillation (widen dilation to `5x5` patches if needed).

4. **Pillar 3 — Discrete `2-3` Step Unrolled Perceptual, Edge & Erasure Distillation (`2,000` Updates, Rank 32, Alpha 32)**:
   - Schedule-aligned velocity Reflow loss (`50%` on `get_rf_schedule(3, mu=1.5)[:-1]` ± `0.015` jitter, `50%` on `U(0.01, 0.99)`).
   - Unrolled `2`-step / `3`-step trajectory loss on `50%` of micro-batches:
     `L_unroll = L1 + 0.35 * LPIPS + 3.0 * weighted_L1(fabric + 3*logo) + 1.5 * sobel_edge_L1(dilate(logo) + boundary(fabric)) + 2.0 * weighted_L1(erase)`
   - Pose-warped SDEdit warm-refresh support (`20%` of 2-step unrolled batches starting from `t_start = 0.28`).

5. **V5.0 Acceptance & Live Hot-Swap Gates**:
   - Held-out `16:9` Val (`>= 60` pairs, `3` CFG-free steps): `PSNR >= 28.80 dB`, `SSIM >= 0.948`, `LPIPS <= 0.052`.
   - Colab T4 keyframe round-trip `<= 2.6 s` (`<= 1.0 s` on L4/A100); Chrome `1280x720` `min_5s_window_fps >= 24 FPS`; `face_alpha == 0` across all 6 blind poses + 2 close-ups; crisp single twin-mountain print + clean collar/raised-arm sleeve erasure.
   - Archive `fashn_v15_fast_lora_v50.safetensors` + all logs/evaluations to private GitHub LFS (`SHA-256` verified), then hot-swap `:8780` + `:8769` + `:8768` to V5.0.
