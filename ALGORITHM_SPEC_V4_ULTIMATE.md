# Virtual Try-On V4.0 ("Best-Visual-Quality First") — Direct Few-Step Distilled `FASHN VTON v1.5` + `LiveMirror` 30 FPS Optical-Flow Mirror & Upgraded Pretrained `PFWarpTryOnV31`

## 0. Executive Architectural Decision ("哪个效果最好就行")

The user granted full architectural authority with one clear criterion: **maximize real-world webcam visual try-on realism above all else**, while preserving 100% of datasets, checkpoints, logs, and notebooks in `artifacts_archive/` and GitHub LFS (`Userwei0418/virtual-try-on-training`).

### Why Pure Small Student Networks Hit a Ceiling — And How V4.0 Reaches True SOTA Realism
Even with pretrained ImageNet + RAFT backbones, a ~15–25M single-pass CNN student (`PFWarpTryOnV31`) has lower generative skin/drape fidelity than **`FASHN VTON v1.5` (`972M` pixel-space MMDiT, `Apache-2.0`)**, which already achieves near-flawless photorealism on bulky jackets, popped collars, long sleeves, crossed arms, and 40° turns (`fashn-front.png`, `fashn-contrast.png`, `fashn-turn40.png`).

Therefore, **V4.0 ships a unified Dual-Tier Real-Time Engine (`LiveMirror` + Pretrained Student)** on `:8768` / `:8769`:

1. **Primary Best-Quality Mode (`fashn_livemirror` — DEFAULT UI MODE)**:
   - **Direct Base Model Reuse**: Runs **`FASHN VTON v1.5` (`972M`, `Apache-2.0`)** directly at runtime, accelerated **`10x–15x`** via a **Few-Step Trajectory / Consistency LoRA (`20 steps CFG=1.5 -> 3–4 steps CFG=1.0` with cached flat-lay garment conditioning)** trained on our `3,000+` real-person dataset on Colab H100/A100!
   - **Zero-Lag `30 FPS` Display (`LiveMirror` Asynchronous Keyframe + Dense Optical Flow, arXiv:2611.30461)**:
     - The display loop NEVER waits for diffusion. Every `33 ms` (`30 FPS` at `1280x720` `16:9`), dense optical flow (`OpenCV DIS` ultrafast `< 4 ms` or `RAFT-Small` MPS) warps the latest `FASHN 1.5` try-on RGBA layer `(edit_rgb, edit_alpha)` from the keyframe's source camera frame $I_k$ to the current camera frame $I_t$ (using `PFWarpTryOnV31` for instant Frame-0 warm start before Keyframe 1 arrives!).
     - Every new `FASHN 1.5` keyframe enters smoothly through a **`5`-frame cross-fade** using a **fixed noise seed** so consecutive keyframes do not flicker.
     - Supports **both** local Apple M5 (`24 GB` unified memory `BF16/FP16` background keyframe worker) **and** an optional remote `--remote-gpu-url` fast Colab H100/A100 worker (`~110–180 ms` per `972M` keyframe!).
2. **Instant Every-Frame Local Fallback Mode (`pretrained_v31`) — With Two Mandatory Bug Fixes in `pf_warp_tryon_v31.py`**:
   - Keeps `PFWarpTryOnV31` (`selfie_multiclass_256x256` + `torchvision` `raft_small` + `resnet34`/`convnext_tiny`) as the instant `< 26 ms` Frame-0 initializer and 100%-offline high-FPS mode, **fixing two bugs just audited in `training/pf_warp_tryon_v31.py`**:
     - **Bug Fix 1 (`pf_warp_tryon_v31.py:55` & `:161`)**: `SemanticSynthesis` currently sets `width = 24` (`lateral(c, 24)`), crushing `512/768`-ch pretrained features into a 24-ch bottleneck, and defaults to `mobilenet_v3_large`. Upgrade `width` to **`64`** and default backbone to **`resnet34`** (or `convnext_tiny` if M5 FP16 `p50 <= 26 ms`) so bare-arm/neck skin inpainting preserves full pretrained representation power!
     - **Bug Fix 2 (`pf_warp_tryon_v31.py:195`)**: `erase = erase_logits.sigmoid() * (1 - head) * old_clothes` multiplies strictly by raw `256x256`-upsampled `old_clothes = parse[:, 4:5]`, which leaves a `4–6 px` un-erased dark fringe around bulky sleeves and collars! Replace `old_clothes` gate with a **dilated soft gate**:
       `dilated_clothes = F.max_pool2d(parse[:, 4:5], kernel_size=11, stride=1, padding=5).clamp(0.15, 1.0)`
       so `erase_logits` can cleanly erase 100% of outer sleeve/collar edges with zero fringe halo!

---

## 1. Direct Few-Step Distillation of `FASHN VTON v1.5` (`training/distill_fashn_lora.py`)

### 1.1 Caching Garment Conditioning & Understanding `FASHN VTON v1.5` Sampling
In `fashn_vton.TryOnPipeline` (`teacher_factory.py:42`):
- Standard Teacher runs `20–30` timesteps WITH Classifier-Free Guidance (`40–60` NFE of `tryon_model`).
- For our target garment (`field-tee-photo.png`, or any user-selected garment cached once on load):
  1. Cache `flat_garment` tensor and `flat_garment_pose` tensor once. If `tryon_model` processes garment tokens via a dedicated branch or concatenated sequence, cache any garment-only projections where supported.
  2. Inject **LoRA adapters (`rank = 32, alpha = 32`, zero-init output projection)** into the linear attention & MLP layers of `teacher.tryon_model` (only `~15–30M` trainable parameters in BF16 while keeping the `972M` base weights 100% frozen!).

### 1.2 Guidance + Step Distillation Objective (`20 Steps CFG -> 3–4 Steps CFG-Free`)
Train the `FASHN 1.5` Fast-LoRA on Colab H100/A100 (`BF16`, ~2,000–3,000 steps, ~25–35 mins on A100/H100) using our `3,000+` real-person `(person, 20-step-teacher)` pairs:
1. **Direct Trajectory / Reflow Matching + `3–4` Step Unrolled Pixel & LPIPS Loss**:
   - Because we already generate exact `(person_i, z_seed_i -> teacher_20step_i)` deterministic pairs using fixed noise `seed_i` in Stage 1 (`teacher_v31.py`), **Rectified-Flow / Reflow + Few-Step Unrolled Distillation** is exact and rock-solid:
     - **Reflow Straightening Loss**: Given deterministic noise $z_0$ (from `seed_i`) and clean `20`-step Teacher image $x_1 = \text{teacher\_rgb} \in [-1, 1]$, along straight line $x_t = (1 - t) x_1 + t z_0$ (matching `fashn_vton`'s exact flow/diffusion schedule parameterization — inspect `self._sample` in `fashn_vton` first to match its exact `t` convention and velocity/x0 prediction target!), train the **single CFG-free pass** `model_lora(x_t, t, cond)` to match either the straight reflow velocity $(z_0 - x_1)$ / Teacher's CFG-guided prediction `v_cfg(x_t, t)`!
     - **End-to-End `3`-Step / `4`-Step Unrolled Reconstruction Loss (on `25%` of steps or Stage B polish)**: Unroll the exact `3`-step (or `4`-step) CFG-free sampler from fixed $z_0$ to $\hat{x}_1$ and minimize `L1(x1_hat, teacher) + 0.35 * LPIPS(x1_hat, teacher) + 2.5 * weighted_L1(x1_hat, teacher, logo_plus_garment_mask)`!
   - **Acceptance Gate for Fast-LoRA (`3` or `4` CFG-free steps vs. `20`-step Teacher on held-out val + 6 blind poses)**:
     - `PSNR >= 28.5 dB`, `SSIM >= 0.92`, `LPIPS <= 0.055`!
     - Verify visually on all 6 blind poses (`front`, `side`, `arm`, `contrast`, `turn40`, `crossed`) + `16:9` close-up frames: crisp twin-mountain print, zero orange fog, complete erasure of collars/long sleeves/jackets!

---

## 2. Full-Frame `16:9` Wide-Person Framing & `LiveMirror` `30 FPS` Optical-Flow Compositor (`engine/livemirror_engine.py` & `dist/`)

### 2.1 Zero-Box `16:9` Framing for `FASHN VTON v1.5`
- Why did V2.0 create a `480x720` center stamp box on `1280x720`? Because it cropped `w = 480 px` (`37.5%` of width)!
- How `fashn_livemirror` handles `1280x720` (`16:9`) close-up webcams with **ZERO crop box**:
  1. Detect full upper-body + sleeves bounding box from `selfie_multiclass_256x256` (`person_mask = hair + body_skin + face_skin + clothes + accessories`) unioned with MediaPipe shoulders/elbows/wrists, expanded by `18%` margin (covering `100%` of wide shoulders and puffy sleeves even if `1080 px` wide!).
  2. Fit this wide person ROI into `FASHN`'s `2:3` inference canvas (`384x576` for fast live mode, `576x864` for HQ mode) using **`resize_pad` (reflection/edge-padded top/bottom letterbox — NEVER clipping left/right shoulders!)**, run `3–4` step CFG-free `FASHN 1.5 Fast-LoRA`, unpad back to the `16:9` frame, and extract the clean semantic edit matte:
     - `new_parse = selfie_multiclass(fashn_rgb)`
     - `edit_alpha = smooth_feather(clamp(old_parse["clothes"] + new_parse["clothes"] + significativo_diff_outside_face, 0, 1) * (1 - face_hair_keepout))`
     - Outside `edit_alpha`, `100%` of the user's native `1280x720` face, hair, and room background remain untouched with **zero rectangular border anywhere**!

### 2.2 `LiveMirror` 3-Rule Real-Time `30 FPS` Display Loop
1. **Never Block Display (`30 FPS` Camera Rate)**:
   - On every incoming `576x320` / `1280x720` frame (`30 FPS`), if Keyframe $K_0$ hasn't arrived yet (first `~0.3s`), render immediately with `PFWarpTryOnV31` (`< 25 ms` on M5).
2. **Every Displayed Frame Warps the Latest Keyframe via Fast Dense Optical Flow (`< 5 ms`)**:
   - Maintain `(I_key_gray, edit_rgb_key, edit_alpha_key)` from the latest completed `FASHN 1.5 Fast-LoRA` keyframe (and `I_prev_key` during cross-fade).
   - Compute fast dense optical flow `flow_k_to_t = cv2.DISOpticalFlow_create(PRESET_ULTRAFAST).calc(I_key_gray, I_curr_gray, None)` at `320x180` (`~2.5 ms` on M5 CPU, zero GPU contention with Metal!) and bilinearly warp `(edit_rgb_key, edit_alpha_key)` onto the current frame, masked by live `(1 - current_face_hair_keepout)` so even if you nod or move your hands in front of your face, face/hair never get occluded!
3. **Smooth `5`-Frame Cross-Fade + Smart Motion Trigger**:
   - When background `FASHN 1.5 Fast-LoRA` finishes $K_{n+1}$ (from local M5 MPS/BF16 worker OR connected Colab GPU fast endpoint), warp **both** $K_n$ and $K_{n+1}$ to current frame $I_t$ and cross-fade linearly over `5` display frames (`165 ms`), using a fixed random seed per session for temporal coherence.

---

## 3. Execution Order & Zero-Loss Provenance (`artifacts_archive/v30/` & `v40/`)

1. **Complete `3,000+` Real-Person Dataset + Stage 1 FASHN Labeling on Colab A100/H100**:
   - Keep `real_sources_v31.py` + `teacher_v31.py` rescuing the clean V2.0 Flow pairs (`~380`) + labeling `~3,000` permissive real-world human portraits (`COCO / OpenImages / Wikimedia / Unsplash`, `0%` CG, zero `blind_test_6` overlap).
2. **Train BOTH in the Same Colab A100/H100 Session (Maximizing GPU ROI Before Releasing Runtime)**:
   - **Job A (`distill_fashn_lora.py`)**: Distill `FASHN VTON v1.5` (`Apache-2.0`) to `3–4` CFG-free steps (`fashn_v15_fast_lora.safetensors`), verifying `PSNR >= 28.5 dB / LPIPS <= 0.055` vs. 20-step Teacher and `6/6` crisp blind poses!
   - **Job B (`train_student_v31.py` with `width=64`, `resnet34`/`convnext_tiny`, and dilated `old_clothes` fix)**: Train `PFWarpTryOnV31` (`student_v31_fused_fp16.safetensors`) on the exact same `3,000+` real-person dataset as the `< 26 ms` instant warm-start & offline local M5 engine!
3. **Deploy `LiveMirror + V3.1` Unified Server on `:8768` / `:8769` & Archive Everything to GitHub LFS**:
   - Default `#render-mode` in `dist/index.html` to **`fashn_livemirror` (`高画质实时试衣（FASHN 1.5 少步蒸馏 + 30FPS 光流追帧）`)**, with **`neural` (`极速离线逐帧（PF-WarpTryOn V3.1 预训练）`)** right below it in the selector!
   - Visually inspect all 6 blind poses AND `16:9` `1280x720` close-up webcam tests (both normal T-shirts/shirts and wide bulky outerwear) in **both** modes, archive all datasets, logs, LoRA weights, V3.1 weights, and evaluations to `artifacts_archive/` + GitHub LFS (`Userwei0418/virtual-try-on-training`), and stop the Colab GPU immediately after verification!
