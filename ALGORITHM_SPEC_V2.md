# PF-WarpTryOn V2.0 Architectural Remediation & Real-Time Webcam Upgrade Spec

## 0. Root-Cause Diagnosis of V1.1 Failure (`0/6` Blind Poses Approved, `8–9 FPS` Browser)

Line-by-line code and layer-strip audit of V1.1 (`bdc52e3`) identified five root causes behind the failed acceptance gate (`val PSNR 21.57 dB`, `contrast PSNR 11.17 dB`, `turn40 PSNR 8.49 dB`, missing chest logo, black face spill, and `8–9 FPS` Chrome playback):

1. **P0-1 — Upside-Down Torso Quad in `rasterize_pose_9ch` (`training/pose_and_losses.py:108`)**:
   - In frontal/webcam coordinates, MediaPipe `ls = pts[11]` has `x ≈ 0.70` and `rs = pts[12]` has `x ≈ 0.30`, so `dx = (rs[0] - ls[0]) / span ≈ -1.0`.
   - When hips (`23, 24`) fell below the frame (`lh[3] < 0.35`, which occurs on `contrast.png`, `turn40.png`, and almost every laptop desk webcam), `down_x, down_y = -dy, dx` evaluated to `(0, -1.0)` — **flipping the `out[0]` torso quad 180° upward over the user's face and head (`y = -0.23 .. 0.49`)**. This directly caused `alpha_roi` to paint a black T-shirt cloud over the face on `contrast`, `turn40`, and live close-up webcam tests.
2. **P0-2 — Unanchored Flow Collapse & Vanished Chest Print (`pf_warp_tryon_model.py` + `train_student.py`)**:
   - `PyramidalAppearanceFlowNet` concatenated unaligned flat-lay `garment` features with `person` features (`flow` initialized to `0`, no pose-to-garment geometric prior, and no 1st-order Jacobian non-folding constraint).
   - Because 98% of the graphite tee is solid dark gray (`∇I ≈ 0`), spatial warp gradients vanished except on the tiny logo, causing `flow` to fold out of bounds (`warped_alpha -> 0` in `layers-front.jpg`).
   - Worse, `logo_l1` multiplied predicted `warp(logo_uv)` by `fabric`; once `warp(logo_uv)` drifted off the torso, logo supervision dropped to zero, and `TryOnResUNet` fell back 100% to `i_gen` (a blurry, printless black blob).
3. **P0-3 — 15px Dilated Blurred Mask Halo & Half-Resolution Seam Blur (`teacher_factory.py:145` + `generator_divisor=2`)**:
   - `change_mask` dilated `changed` with a `15x15` ellipse plus `9x9` blur while `inner_rgb` remained unconstrained (dark black) outside the true shirt boundary, creating a 15-pixel dark smudge halo around bare arms, necks, and backgrounds, worsened by `generator_divisor=2` upsampling `alpha_roi` from `192x288`.
4. **P0-4 — Small Static Training Pool (`242` Pairs) & Zero Close-Up Webcam Augmentation (`train_student.py`)**:
   - Training used only `242` mostly knees-up pairs without zoom/crop/hip-dropout augmentation, failing to erase bright collars/long sleeves (`contrast`, `turn40`) and overfitting after Phase B Epoch 23. Meanwhile, `504` curated `576x864` Google Flow V1.2 real-motion webcam & hard-collar frames are ready on disk in `artifacts_archive/datasets/flow_v12_assets/`.
5. **P1-5 — Frontend Defaulting to `2D Mesh` + Chrome `8–9 FPS` Contention (`dist/index.html`, `dist/neural-stream.js`, `engine/realtime_server.py`)**:
   - `dist/index.html` still defaulted `#render-mode` to `mesh` (`旧版 2D 网格`) instead of `neural`.
   - In `neural` mode, `crop.getContext("2d", { willReadFrequently: true })` forced CPU software canvas readback on macOS Chrome, `realtime_server.py` ran CPU NumPy `rasterize_pose_9ch` inside `asyncio.to_thread` contending on the Python GIL with MPS inference, cold Metal shader compilation lacked startup warmup (`p95 = 247 ms`), and strict 1-frame stop-and-wait WebSocket lockstep capped Chrome playback at `8–9.3 FPS`.

---

## 1. Mandatory V2.0 Architecture & Geometry Fixes

### 1.1 Exact Anatomical Orientation, Head Keep-Out & Analytical `uv_prior` (`training/pose_and_losses.py` & `training/coordinates.py`)
1. **Fix Hip Fallback Vector & Aspect Ratio**:
   - Let `u = (ls[:2] - rs[:2]) / span` (viewer-right unit vector in normalized `[0, 1]` coordinates).
   - Define `down = np.array([-u[1], u[0]])` (or Torch equivalent). Enforce downward anatomical orientation:
     - If `nose[3] > 0.2` and `dot(down, s_mid - nose[:2]) < 0`: `down = -down`.
     - Else if `down[1] < 0`: `down = -down`.
   - Account for the `2:3` aspect ratio (`WIDTH=384, HEIGHT=576`, `W/H = 2/3`): when `min(lh[3], rh[3]) < 0.45`, estimate hip anchors smoothly as:
     `hip_mid = s_mid + down * (span * 0.985)`, `lh_est = hip_mid + u * (span * 0.39)`, `rh_est = hip_mid - u * (span * 0.39)`.
     Blend `lh_xy = w_hip * lh[:2] + (1 - w_hip) * lh_est` with `w_hip = clip((min(lh[3], rh[3]) - 0.25) / 0.35, 0.0, 1.0)` so hip transitions near the bottom camera edge are $C^0$-continuous with zero jump.
2. **Add Channel 9: Explicit Face/Head Protection Mask (`head_keepout`, expanding pose raster to `10` channels)**:
   - Construct a soft keep-out mask (`[0, 1]`) covering visible head/face landmarks (`0..10`: nose, eyes, ears, mouth) dilated by `0.24 * span` horizontally and `0.28 * span` vertically, gated strictly above the collar line `(grid - (s_mid - 0.13 * span * down)) · down < 0`.
   - Inside `PFWarpTryOnLite.forward()`, subtract `12.0 * head_keepout` from `alpha_roi_logits` before `sigmoid` so `alpha_roi` is guaranteed `< 1e-5` over the face and head in every framing.
3. **Analytical Pose-to-Garment Coarse Grid (`compute_uv_prior -> [B, H, W, 2]` in `[-1, 1]`)**:
   - Extract deterministic canonical garment anchors once from `canonical_garment(field-tee-photo.png)` (`384x576` RGBA):
     - Alpha bounding box `[x0, y0, x1, y1]`, `bw = x1 - x0`, `bh = y1 - y0`.
     - Lower-trunk (`y ∈ [y0 + 0.58*bh, y0 + 0.90*bh]`) median left and right alpha edges `[gx_R, gx_L]` (viewer-left `gx_R` = wearer's right side `12/24`; viewer-right `gx_L` = wearer's left side `11/23`).
     - Canonical garment torso corners in normalized `[0, 1]` coordinates:
       `RS_g = (gx_R / W, (y0 + 0.14 * bh) / H)`, `LS_g = (gx_L / W, (y0 + 0.14 * bh) / H)`,
       `RH_g = (gx_R / W, (y1 - 0.03 * bh) / H)`, `LH_g = (gx_L / W, (y1 - 0.03 * bh) / H)`.
   - Given person torso corners `(rs_xy, ls_xy, rh_xy, lh_xy)` in `[0, 1]` (with slight shoulder seam width alignment `1.04x` and 3D yaw chest-center foreshortening offset `+0.06 * yaw * span * u`):
     - Solve the batched 2D affine least-squares map $A \in \mathbb{R}^{B \times 2 \times 3}$ mapping person pixel coordinates $(x, y) \in [0, 1]^2$ to garment normalized coordinates $(u_g, v_g) \in [0, 1]^2$, then convert to `grid_sample` pixel-center coordinates `uv_prior = uv_g * 2.0 - 1.0` (`[B, H, W, 2]`).
   - **Pure Vectorized PyTorch Implementation**: Implement both `rasterize_pose_10ch_torch(pts_33, H, W)` and `compute_uv_prior_torch(pts_33, garment_anchors, H, W)` in pure vectorized `torch` (`pose_and_losses.py`) so the **exact same code** runs on `cuda` during Stage 2 training and on `mps` (`< 0.5 ms`, zero CPU/NumPy GIL contention) during real-time inference!

### 1.2 `PFWarpTryOnLite` V2.0 (`PoseAnchoredFlowNet` + `FullResSkipTryOnUNet`)
1. **Coarse-Registered Residual Appearance Flow (`PoseAnchoredFlowNet`)**:
   - Compute `coarse_warp = grid_sample(garment_rgba, uv_prior, padding_mode="zeros", align_corners=False)` at full `384x576`.
   - Input to `flow_net`: `cat([person_rgb (3), pose_10ch (10), coarse_warp (4), uv_prior_chw (2)])` (`19` channels, `flow_divisor=2`, `base_ch=32`). Because `coarse_warp` is already registered onto the person's torso, local convolutions see aligned person and garment features at identical spatial pixels!
   - Predict bounded residual flow `delta_flow = 0.28 * torch.tanh(raw_flow)` (`[B, 2, H, W]`) and `vis_mask`:
     `sample_grid = uv_prior + delta_flow.permute(0, 2, 3, 1)`
     `warped_rgba = grid_sample(garment_rgba, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=False)`
   - Zero-initialize flow head weights/biases so Step 0 of training already renders the crisp graphite tee + rust-orange twin-mountain chest print cleanly on all 6 blind poses!
2. **Native Full-Resolution Shallow Skip Head (`FullResSkipTryOnUNet`)**:
   - Keep `TryOnResUNet` (`stem_stride=2`, `base_ch=48`) for fast multi-scale context (`192x288 -> 24x36 -> 192x288`), and add a native `384x576` shallow skip path:
     - `hr_in = cat([person_rgb (3), pose_10ch (10), warped_rgba (4), vis_mask (1)])` (`18` channels at `384x576`).
     - `hr_feat = Conv3x3_BN_SiLU(18 -> 24, stride=1)`
     - Fuse `interpolate(u1, size=(576, 384))` (`48` ch) + `hr_feat` (`24` ch) via `Conv1x1_BN_SiLU(72 -> 24) -> DepthwiseSeparableResBlock(24) -> Conv3x3(24 -> 8)`.
   - All `BatchNorm2d` layers must fold cleanly in `fuse_student_for_inference()` with max FP32 fusion error `<= 1e-5`.
   - Output `alpha_comp_logits` alongside `alpha_comp = sigmoid(alpha_comp_logits) * warped_alpha` so `alpha_comp_logits` receives direct `fabric` mask supervision.

---

## 2. Dataset Expansion (`Flow V1.2` Integration) & Supervision Fixes

### 2.1 Archive & Label the `504` Curated Google Flow V1.2 Frames
1. Preserve all V1.1 artifacts (`runs/v11-20261205T053817Z`, checkpoints, evaluations) intact. Start a new run branch `runs/v20-<UTC_TIMESTAMP>` and commit `artifacts_archive/datasets/flow_v12_assets/` (`SUMMARY.json`, `ASSET_CATALOG.jsonl`, `raw_videos/`, `raw_quads/`, `extracted_frames_576x864/`, `flow-v12-frames.zip`) to Git LFS.
2. Register the `504` standardized `576x864` frames from `artifacts_archive/datasets/flow_v12_assets/extracted_frames_576x864/` into the source pool as photorealistic real-motion/hard-case candidates (grouped by `job_id` as `identity` so train/val split has **zero clip leakage**; keep `blind_test_6` 100% untouched and isolated!).
3. Run incremental **Stage 1 (`FASHN VTON 1.5`)** on Colab H100/A100 (`BF16`):
   - Reuse all `310` existing V1.1 labeled pairs without recomputing Teacher diffusion, and label only the new Flow V1.2 frames (relax `PoseReader` crop check so chest-up webcam frames where shoulders + nose + elbows are visible pass cleanly even when hips have `visibility < 0.35`!).
   - Re-generate tight masks (`change.png`, `fabric.png`, and `pose33.npy`) for all accepted pairs using the **fixed tight `change_mask`** below:
     - `changed = (mean_absdiff > 18)` inside anatomical upper-body bounds (using the **fixed downward `down` vector**, cutting out `head_keepout`), morphological close `5x5`, dilate **only `3x3`** (NOT `15x15`!), and soft feather `GaussianBlur(5x5, sigma=1.0)`.
     - Also save or compute on-the-fly `boundary_ring = max_pool2d(change, 15, 1, 7)` so `inner_rgb` is supervised across the entire seam neighborhood.
   - Cap synthetic `PERSP` MakeHuman CG to **`<= 15%`** of Stage 2 training samples so `>= 85%` are photorealistic photos + Flow Veo 3.1 webcam frames.

### 2.2 Multi-Scale Webcam Framing Augmentation & Non-Collapsible Loss Suite (`training/train_student.py`)
1. **Online Webcam Framing Augmentation in `TeacherPairs` (`split == "train"`)**:
   - Load `person`, `teacher`, `change`, `fabric`, and `pose33.npy` (`[33, 4]`).
   - With `p = 0.75`, apply synchronized random webcam zoom & framing shift (`scale ∈ [0.58, 1.0]`, centering around shoulders/upper-chest so `40%+` of training batches have chest-up close-up framing matching `contrast`, `turn40`, and laptop desk webcams!), transforming `person`, `teacher`, `change`, `fabric` identically and transforming `pose33[:, :2]` into the zoomed crop before computing `pose_10ch` and `uv_prior`.
   - With `p = 0.35` (and automatically whenever zoomed hip `y > 0.98`), set `pose33[[23, 24], 3] = 0.02` during training so the network explicitly masters hip-occluded desk-webcam framing!
2. **Loss Suite (Closing Every Collapse Loophole)**:
   - Define `teacher_logo = logo_mask_rgb(target) * fabric` and `warped_logo = grid_sample(logo_uv(garment), sample_grid)`.
   - **Phase A (`15` epochs, Flow Warmup)**:
     - `loss_warp_l1 = weighted_mean(|warped_rgb - target|, fabric)`
     - `loss_logo_bce = BCE(warped_logo.clamp(1e-4, 1-1e-4), teacher_logo)`
     - `loss_logo_l1 = 4.0 * weighted_mean(|warped_rgb - target|, torch.maximum(warped_logo.detach(), teacher_logo))`
     - `loss_alpha = L1(warped_alpha, fabric) + 0.25 * BCE_with_logits(vis_logits, fabric)`
     - `loss_prior = 0.12 * |delta_flow|.mean()` + `0.5 * jacobian_folding_loss(sample_grid)` + `0.25 * second_order_flow_smoothness(delta_flow)`
   - **Phase B (`65` epochs, Joint End-to-End Distillation, `CosineAnnealingLR` `2e-4 -> 1e-5`, flow `lr = 5e-5`)**:
     - `loss_l1 = L1(output_rgb, target)` + **`1.5 * weighted_mean(|inner_rgb - target|, boundary_ring)`** (eliminates dark border halos!)
     - `loss_logo = 4.5 * weighted_mean(|output_rgb - target|, torch.maximum(warped_logo.detach(), teacher_logo)) + 0.5 * BCE(warped_logo.clamp(1e-4, 1-1e-4), teacher_logo)`
     - `loss_grad = 1.0 * gradient(output_rgb, target, 1.0 + 3.0 * torch.maximum(warped_logo.detach(), teacher_logo))`
     - `loss_lpips = 0.30 * perceptual(output_rgb * 2 - 1, target * 2 - 1).mean()`
     - `loss_masks = 0.60 * BCE_with_logits(alpha_roi_logits, change_mask) + 0.40 * BCE_with_logits(alpha_comp_logits, fabric) + 2.0 * weighted_mean(alpha_roi, head_keepout)`
     - `loss_identity = 1.0 * weighted_mean(|output_rgb - person|, 1.0 - boundary_ring)`
     - `loss_flow_reg = 0.08 * |delta_flow|.mean() + 0.40 * jacobian_folding_loss(sample_grid) + 0.20 * second_order_flow_smoothness(delta_flow)`
     - `loss_temporal = 0.25 * jitter_loss(...)`
     - `loss_gan = 0.02 * adv` (activate after epoch 20 with reduced weight `0.02` + `R1` or spectral norm so GAN sharpens knit texture without degrading validation PSNR as happened in V1.1 epochs 24–60!).

---

## 3. Real-Time Apple M5 & Chrome `>= 24–30 FPS` Pipeline Upgrades

1. **Default Neural UI Mode (`dist/index.html` & `dist/app.js`)**:
   - Make `neural` (`神经实时试衣（PF-WarpTryOn-Lite V2）`) the default `selected` option in `#render-mode` (`let rendering = "neural"`). If WebSocket connection to `ws://127.0.0.1:8769/ws` fails when camera starts, display a clear status message and allow manual fallback to `mesh` or `raw`.
   - Disable `maskWorker` completely while `rendering === "neural"`.
2. **Eliminate Browser CPU Readback & Stop-and-Wait Lockstep (`dist/neural-stream.js` & `engine/realtime_server.py`)**:
   - Remove `{ willReadFrequently: true }` on the GPU crop canvas (or use fast `OffscreenCanvas` / WebGL / `maxInFlight = 2` pipelined binary frames).
   - Decouple display rendering from WebSocket RTT: draw the live `30 FPS` mirrored camera feed on every `requestAnimationFrame` and composite the latest received neural RGBA patch (`output` canvas) at its tracked ROI so visual camera motion stays buttery-smooth `30 FPS` while neural patches update at `>= 24–30 FPS`!
   - In `RealtimeEngine.__init__()`, run `5` warmup iterations on `mps` (`384x576` FP16) and call `torch.mps.synchronize()` so cold Metal shader compilation never inflates evaluation or live `p95` latency.
   - Run `rasterize_pose_10ch_torch` + `compute_uv_prior_torch` directly on `mps` inside `RealtimeEngine.infer()` (removing `asyncio.to_thread(rasterize_pose_9ch)` completely).
3. **Permissive License Check (`training/verify_acceptance.py`)**:
   - Approve standard permissive open-source licenses (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `PSF-2.0`) for runtime dependencies (`torch`, `numpy`, `pillow`, `fastapi`, `uvicorn`, `safetensors`), while strictly rejecting non-commercial (`CC-BY-NC`, SegFormer) or GPL weights/packages at runtime.

---

## 4. V2.0 Acceptance Gates (All Must Pass Before Declaring Done)
- **Held-Out Validation vs. Teacher**: `PSNR >= 26.5 dB` (target `>= 27.5 dB`), `SSIM >= 0.90`, `LPIPS <= 0.09` (target `<= 0.065`).
- **6 Blind Poses (`front`, `side`, `arm`, `contrast`, `turn40`, `crossed`) Visual Audit**:
  - `6 / 6` approved: crisp rust-orange twin-mountain chest print clearly visible and geometrically foreshortened on `front`, `side`, `contrast`, `turn40`, and partially visible above arms on `arm`/`crossed`;
  - Zero black spill onto face/neck/background on `contrast` and `turn40` (`contrast` & `turn40` `PSNR >= 22 dB`, up from `11.17 / 8.49 dB`);
  - Bright red polo collar (`contrast`) and yellow sleeves (`turn40`) cleanly replaced; foreground bare arms (`arm`, `crossed`) sharp with zero dark smudge halo.
- **Apple M5 & Chrome Live Speed**:
  - Warmed-up M5 FP16 `model_p50 <= 28 ms`, `model_p95 <= 35 ms`;
  - Chrome 720p camera neural throughput `>= 24 FPS` (display `30 FPS`), verified on live/virtual camera and archived with full SHA-256 provenance to `artifacts_archive/` and GitHub LFS (`Userwei0418/virtual-try-on-training`).
