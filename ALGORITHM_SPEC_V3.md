# PF-WarpTryOn V3.0 Full-Frame 16:9 & Texture-Decoupled Architectural Spec

## 0. Forensic Post-Mortem of V2.0 (`bdfd744`) & Live Webcam Screenshot (`4918A320-5F4C-404F-AD30-AF062694C9D1.png`)

V2.0 (`runs/v20-20261205T075720Z`) eliminated 100% of V1.1's face black-spill (`face_alpha = 0.000000` across all 6 poses) and reduced standalone Apple M5 FP16 latency to `p50 = 20.0 ms / p95 = 26.3 ms` (`29.06 FPS` display). However, both the 6-pose blind benchmark (`val PSNR 21.44 dB / SSIM 0.819 / LPIPS 0.267`, `0/6` visually approved) and the user's real live webcam test (`4918A320-5F4C-404F-AD30-AF062694C9D1.png`) failed due to **four exact root causes** verified in code and visual layer strips:

1. **P0-A — `480x720` Portrait Sub-Crop "Stamp Box" on `1280x720` (`16:9`) Webcam (`dist/neural-stream.js:19` & `training/coordinates.py:28`)**:
   - `videoCrop` enforced an in-bounds `2:3` portrait sub-crop inside the `1280x720` (`16:9`) webcam frame: `h <= 720 => w = h * 2 / 3 <= 480 px` (**only `37.5%` of the `1280px` camera width**).
   - In `4918A320-5F4C-404F-AD30-AF062694C9D1.png`, the user sits at normal desk distance wearing a wide dark-grey puffy fleece jacket spanning `~85%` (`~1080 px`) of frame width with nose/eyes cropped above `y = 0`.
   - Result: V2.0 cropped a narrow `480px` vertical strip down the middle of the chest (`ls.x > 1.0`, `rs.x < 0.0` outside the crop), pasting a stark dark rectangular cutout box on the center chest while leaving both shoulders and bulky sleeves 100% untouched outside the `480px` box.

2. **P0-B — Double-Vision "Blurry Orange Cloud + Shrunken Warped Print" (`training/pose_and_losses.py:189` & `training/pf_warp_tryon_model.py:389`)**:
   - `compute_uv_prior_torch` solved 4-point affine least-squares mapping **internal bone joints** (`1.04 * shoulders = ±0.52 * span` and pelvic hip sockets `23/24 = ±0.39 * span`, average half-width `0.455 * span`) onto the canonical garment's **outer fabric trunk edges** (`gx_R..gx_L`, width `0.58`, equivalent to `±0.63 * span`). This compressed `coarse_warp` and its chest print to `~0.60x–0.70x` of Teacher's true garment scale (`layers-front.jpg` shows a pinched hourglass tee with a tiny mountain logo).
   - `PoseAnchoredFlowNet` (`3` down-stages, `0.12 * |delta_flow|` penalty pulling offsets back toward `uv_prior`) could not expand global shirt scale to match Teacher.
   - Because `inner = lerp(i_gen, rgb * shading, alpha_comp)` allowed unconstrained `alpha_comp` inside the garment, `FullResSkipTryOnUNet` minimized `4.5 * logo_l1` by turning down `alpha_comp` on the chest and **making `i_gen` hallucinate a giant blurry sunset-orange cloud**, producing the exact double-vision artifact ("blurry orange fog + small displaced sharp triangle") seen in `4918A320-5F4C-404F-AD30-AF062694C9D1.png` and all 6 rows of `v20/evaluations/static_6pose_quads/overview.jpg`.

3. **P0-C — `88.7%` (`447 / 504`) of Google Flow Real-Motion/Hard-Case Pairs Falsely Rejected by Legacy `qc()` (`training/teacher_v20.py:82` & `teacher_factory.py`)**:
   - `teacher_v20_summary.json` shows `504` Flow frames were diffused by FASHN VTON 1.5, yet **only `57` (`55` train, `2` val) were accepted** (`447` rejected!).
   - Visual audit of `v20/evaluations/preflight/teacher-rejected-audit.jpg` (`popped_collar_navy_polo`, `hoodie_drawstrings_cross`, `longsleeve_raglan_erasure`) confirmed FASHN Teacher's outputs are photorealistic ground truth, falsely rejected because erasing long-sleeve cuffs/hoodies into bare wrists naturally alters pixels near `(wrist + index)/2` (`hand_patch_drift < 20 dB`), shifts elbow MediaPipe detections slightly (`visible_landmark_drift > 0.10`), or has close-up framing near the top edge. All `447` already-diffused `teacher.png` files are preserved on disk in `artifacts_archive/v20/datasets/rejected_qc/`.

4. **P1-D — Chrome `12.50 FPS` Neural Update Rate Under Concurrent WebGL + Raw RGBA Contention (`chrome_720p_transport.json`)**:
   - Standalone M5 FP16 latency is `20.0 ms` (`50 FPS`), yet live Chrome `neural_e2e_fps` dropped to `12.50 FPS` (`model 37.9 ms · RTT 83.7 ms`) because `neural-capture-worker.js` ran MediaPipe WebGL (`416px`) every `24 ms` (`41 Hz`) fighting PyTorch MPS on the M5 GPU, while reading back and transmitting `1.77 MB/frame` of uncompressed RGBA over single-flight WebSocket lockstep.

---

## 1. Mandatory V3.0 Architecture & Geometry Upgrades (`PFWarpTryOnV30`)

### 1.1 Zero-Crop Full-Frame `16:9` Live Webcam + Dynamic Aspect Geometry (`training/coordinates.py`, `training/pose_and_losses.py`, `dist/neural-stream.js`)
1. **Eliminate `videoCrop` Sub-Box on Live Webcam (`100%` Full-Frame `16:9` Coverage)**:
   - For `16:9` live camera streams (`1280x720`), **remove the `2:3` (`480x720`) portrait sub-crop completely**.
   - Run the neural pipeline across the **entire mirrored `16:9` camera frame at `576x320`** (`W=576, H=320`, exact `16:9`, divisible by `32` at every pyramid stage `576x320 -> 288x160 -> 144x80 -> 72x40 -> 36x20`, `184,320` pixels — **17% fewer pixels than `384x576`**) and composite the returned RGBA edit layer across `(0, 0, canvasWidth, canvasHeight)` (`1280x720`).
   - Support both **`2:3` (`384x576`)** (for the 6 static blind benchmarks & Flow `576x864` evaluation) and **`16:9` (`576x320`)** (for live `1280x720` webcam & `16:9` close-up validation) in the exact same aspect-aware `PFWarpTryOnV30` model.
2. **Outer-Garment-Calibrated `compute_uv_prior_torch` & Chin-Only Close-Up Robustness (`pose_and_losses.py`)**:
   - **Never map internal hip sockets (`±0.39 * span`) to outer garment fabric edges!**
   - In `pose_geometry_torch(points, height, width)` (working in isotropic physical units `xy_metric = (x, y * (height / width))`):
     - When `nose` (`points[:, 0, 3] < 0.25`) is off-screen above `y = 0` (as in `4918A320-5F4C-404F-AD30-AF062694C9D1.png`), orient `down` using visible chin/mouth/ears (`points[:, 1:11]`) if any have `vis > 0.25`, else enforce `down[:, 1] > 0`, and synthesize the neck-head centerline anchor as `center_metric - 0.42 * span * down` instead of using invalid invisible `points[:, 0, :2]`.
     - Ensure `_face_keepout` clamps its lower edge strictly at or above `-0.14 * span` along `down` from `center_metric` so chin skin is protected (`alpha = 0`) while the T-shirt crew-neck collar (`-0.05 * span`) is never cut out on close-up frames.
   - **Data-Calibrated Outer Garment Frame for `compute_uv_prior_torch`**:
     - Define the person's outer T-shirt bounding quad in `(center_metric, right, down, span, yaw)`:
       - Foreshortening width factor: `cos_yaw = (1.0 - 0.22 * yaw.abs()).clamp(0.72, 1.0)`
       - Shoulder outer fabric half-width: `w_top = k_top * span * cos_yaw` (initial `k_top = 0.64`)
       - Hem outer fabric half-width: `w_bot = k_bot * span * cos_yaw` (initial `k_bot = 0.60`)
       - Top anchor offset along `down`: `d_top = k_ytop * span` (initial `k_ytop = -0.03`)
       - Bottom hem offset along `down`: `d_bot = k_ybot * hip_proj` where `hip_proj` smoothly blends measured `(hips_mid_metric - center_metric) · down` (clamped to `[0.85 * span, 1.20 * span]`) with `1.02 * span` when hips are off-screen.
       - 3D chest-center yaw shift: `+ k_yaw * yaw * span * right` (initial `k_yaw = 0.08`).
     - **Mandatory Pre-Training Calibration Step (`calibrate_uv_prior`)**: Before Stage 2 training starts, fit/verify the 5 scalar constants `(k_top, k_bot, k_ytop, k_ybot, k_yaw)` on the training split's FASHN Teacher pairs by maximizing `IoU(coarse_warp_alpha, teacher_fabric) + 2.0 * IoU(coarse_warp_logo, teacher_logo)`. Log before/after IoU and render `preflight/uv_prior_calibration_check.jpg` confirming `coarse_warp` chest print scale and placement already match Teacher within `~5%` at Step 0!

### 1.2 Global TPS + Pyramid Residual Flow (`GlobalTPSResidualFlowNet`)
1. Replace the shallow 3-stage `PoseAnchoredFlowNet` with a **4-stage (`1/2 -> 1/4 -> 1/8 -> 1/16`) Global-to-Local Warp Network** (`flow_divisor=2`, `base_ch=32`):
   - **Global 4x4 Control-Grid / Affine Head (Zero-Initialized)**:
     - From the `1/16` bottleneck (`36x20` on `576x320`, `24x36` on `384x576`), pool to a `4x4` spatial control grid via `AdaptiveAvgPool2d((4, 4)) -> Conv1x1(c4 -> 64) -> SiLU -> Conv1x1(64 -> 2)`.
     - Bound control-grid offsets `delta_tps_4x4 = 0.35 * tanh(raw_ctrl)` and upsample smoothly via bicubic/bilinear interpolation to full `(H, W)` (`delta_global`).
     - **Crucial**: Apply **ZERO L1 shrinkage penalty** to `delta_global` (only gentle spatial smoothness `0.05 * tv(delta_tps_4x4)`), so scaling/translating/foreshortening the garment to match each person's build and bulky silhouette pays zero penalty!
   - **Coarse-to-Fine Local Residual Flow**:
     - Warp `garment` first with `uv_tps = uv_prior + delta_global` (or decode residual `delta_local = 0.16 * tanh(raw_local)` through the `1/16 -> 1/8 -> 1/4 -> 1/2` decoder), yielding total sampling grid:
       `sample_grid = uv_prior + (delta_global + delta_local).permute(0, 2, 3, 1)`
     - Sample `warped = F.grid_sample(garment, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=False)`.
     - Also predict 1-channel foreground occluder logits `fg_occ_logits` (or predict `fg_occ_logits` + `erase_logits` in the synthesis head at full resolution).

### 1.3 Strict Texture-Shading Decoupling Law (`No i_gen Hallucination Inside Garment!`)
**Eliminate `alpha_comp` blending between `i_gen` and `warped_rgb` completely.** Replace `FullResSkipTryOnUNet` outputs and composition with an **exact physically decoupled formulation** where `i_inpaint` is mathematically forbidden from painting inside visible garment fabric:

1. **Generator Outputs (`FullResDecoupledTryOnUNet`, `base_ch=48`, `stem_stride=2` + native full-res `hr_stem` skip)**:
   - Input channels (`19` ch): `person_rgb (3) + pose_10ch (10) + warped_rgba (4) + coarse_fg_occ (1) + border_ring (1)` where `border_ring = 4.0 * warped_alpha * (1.0 - warped_alpha)`.
   - Decode two branches:
     - **Low-Frequency 3D Cloth Shading (`lowfreq_shading`)**: Predict 3-channel shading logits from the **`1/8` decoder feature map (`u3`)** (`Conv3x3(c3 -> 3)`), apply `avg_pool2d(3, stride=1, padding=1)`, and bilinearly upsample `8x` to `(H, W)`:
       `shading = 0.52 + 0.88 * torch.sigmoid(shade_lowres_up)` (range `[0.52, 1.40]`).
       Because `shading` has a strict `8px+` low-pass spatial bandwidth, it **can render realistic 3D chest/fold shadows and ambient color temperature, and CANNOT hallucinate fake orange logos or erase crisp chest prints!**
     - **Full-Resolution Inpaint & Mask Head (`raw_hr`)**:
       - `i_inpaint = torch.sigmoid(raw_hr[:, 0:3])`: synthesizes **ONLY** non-garment erased pixels (neck/collarbone skin, bare forearms/wrists where long sleeves or puffy jackets are removed, and disoccluded room background).
       - `seam_trim = 0.06 * torch.tanh(raw_hr[:, 3:6]) * border_ring`: sub-pixel antialiasing/shadow adjustment strictly confined to the 2–3px alpha edge `border_ring` (`0.0` everywhere on the chest and logo!).
       - `fg_occ = torch.sigmoid(raw_hr[:, 6:7])`: foreground occluder probability (bare hands/forearms crossing in front of the shirt on `arm` & `crossed`, or chin).
       - `erase_logits = raw_hr[:, 7:8] - 12.0 * head_keepout`, `erase_alpha = torch.sigmoid(erase_logits) * (1.0 - head_keepout)`: probability that an outside-shirt pixel belongs to old clothing (popped collar, long sleeve, hoodie, puffy jacket) that must be erased and replaced by `i_inpaint`.

2. **Exact Non-Hallucinating Composition Equations**:
   ```python
   # 1. Crisp shaded garment (100% warped flat-lay texture on interior; zero i_inpaint mixing!)
   shaded_cloth = (warped_rgb * shading + seam_trim).clamp(0.0, 1.0)

   # 2. Visible garment alpha (cut out ONLY by head_keepout and foreground crossing arms/hands)
   cloth_mask = warped_alpha * (1.0 - fg_occ) * (1.0 - head_keepout)

   # 3. Outside-garment old-clothing erasure (collars, long sleeves, puffy jackets -> skin/background)
   erase_mask = erase_alpha * (1.0 - head_keepout)
   erased_person = torch.lerp(person_rgb, i_inpaint, erase_mask)

   # 4. Final composited RGB
   output_rgb = torch.lerp(erased_person, shaded_cloth, cloth_mask)

   # 5. Exact algebraic premultiplied/RGBA layer for native 1280x720 browser compositing:
   #    output_rgb == (1 - edit_alpha) * person_rgb + edit_alpha * edit_rgb
   edit_alpha = cloth_mask + erase_mask * (1.0 - cloth_mask)
   edit_rgb = (cloth_mask * shaded_cloth + (1.0 - cloth_mask) * erase_mask * i_inpaint) / edit_alpha.clamp_min(1e-5)
   ```
   - **Why this solves P0-B permanently**: Inside `cloth_mask`, `i_inpaint` has **exact `0.0` weight**. The blurry orange cloud can never exist; the chest print is guaranteed to be sampled directly from `garment_rgba`!

---

## 2. Dataset Rescue (`650+` Real/Flow Pairs) + `16:9` Bulky-Outerwear Close-Up Training (`teacher_v30.py` & `train_student_v30.py`)

### 2.1 Rescue Already-Diffused Flow Pairs at Zero Extra GPU Cost (`training/teacher_v30.py`)
1. Inspect all `447` rejected candidates in `artifacts_archive/v20/datasets/rejected_qc/<sample_id>/` alongside the `307` accepted V2.0 pairs (`reused_v11` + `accepted_flow`) — **without re-running FASHN diffusion on frames that already have `teacher.png`**.
2. Implement **Try-On-Aware V3.0 QC (`qc_v30`)**:
   - **Valid Pose**: Require shoulders `11, 12` valid (`vis >= 0.35`, `span >= 0.12`). Do **NOT** require `nose` (`0`) or `hips` (`23, 24`) to be inside `[0.05, 0.95]` if shoulders/neck are valid (close-up webcam frames are high-value training samples!).
   - **Face Identity Check**: Compute face PSNR **only over visible face landmarks (`0..10` with `vis > 0.35` and `y ∈ [0.03, 0.85]`) strictly above `-0.16 * span`**, requiring `PSNR >= 23.0 dB` when `>= 3` face points are in frame.
   - **Outer Background Preservation Check**: Outside the union of `(dilated person upper-body + sleeves hull)` and `(teacher garment mask)`, require outer background `PSNR >= 22.0 dB`.
   - **Remove False-Positive Sleeve/Wrist Rejections**: Do **NOT** reject frames for `hand_patch_drift` or `elbow/wrist landmark shift <= 0.28` when the source frame contains long sleeves/hoodies/cuffs being erased into bare arms! Instead, check only that Teacher produced plausiblegraphite fabric (`mean luma ∈ [0.08, 0.48]` on central torso) and did not blank/corrupt the frame.
   - Copy all newly rescued pairs into `artifacts_archive/v30/datasets/rescued_flow_pairs/` (preserving `v20/datasets/rejected_qc/` untouched for provenance), expanding real + Flow training/val data from `307` to **`600+` pairs** while keeping clip-level `job_id` group splits (`train` / `val` / `blind_video_test`) and `blind_test_6` **100% isolated**!

### 2.2 Dedicated Bulky-Jacket / Puffy-Fleece & `16:9` Chin-Close-Up Training Distribution
1. **Stage 1 Targeted Hard-Case Top-Up (Optional 4–6 min Colab A100/H100 pass if bulky winter-jacket pairs `< 60`)**:
   - Check how many accepted pairs feature thick hoodies, puffy/fleece jackets, zip-ups, or wide sleeves. Generate/curate `40–80` additional permissive/Flow `16:9` & `2:3` bulky-outerwear / desk-closeup frames (`puffy fleece jacket`, `thick zip hoodie`, `plaid overshirt`, `chin-only desk webcam`) if needed and label with FASHN VTON 1.5 (`BF16`), archiving every input and output under `artifacts_archive/v30/datasets/`.
2. **Mandatory Aspect-Mixed (`2:3` + `16:9`) & Extreme Close-Up Sampling (`train_student_v30.py`)**:
   - Alternate training batches **50% at `2:3` (`384x576`)** and **50% at `16:9` (`576x320`)**!
   - For `16:9` (`576x320`) batches, crop synchronized `(person, teacher, masks)` windows with aspect `16:9` from the `576x864` / `384x576` master pairs at multi-scale framing:
     - **45% Extreme Desk Close-Up (`span_x ∈ [0.42, 0.86]`, top edge slicing through chin/mouth/nose so `nose_y ∈ [-0.12, 0.08]` and `hips_y > 1.05`)** — directly matching `4918A320-5F4C-404F-AD30-AF062694C9D1.png`!
     - **35% Standard Laptop Webcam (`span_x ∈ [0.28, 0.45]`, head + chest + shoulders in frame)**.
     - **20% Wider Upper-Body (`span_x ∈ [0.20, 0.30]`)**.
     - Recompute `pose33` coordinates linearly into the cropped `(W, H)` window (marking landmarks outside `[0, 1]` as `visibility = 0.01` so the network learns exact off-screen nose & off-screen hip behavior!).
3. **Online Bulky-Outerwear Sleeve & Collar Corruption Augmentation (`p = 0.45` on `person_rgb` ONLY)**:
   - During Stage 2 training, with probability `0.45`, synthesize realistic bulky outerwear over `person_rgb` **outside `cloth_mask` (and around the collar/shoulders)** while keeping the clean short-sleeve `teacher` image as ground truth:
     - Dilate upper-arm/forearm/shoulder silhouettes to `1.4x–2.1x` thickness (`puffy sleeve / fleece / raglan jacket` polygon + quilted/checkered/textured shading copied & modulated from clothing patches or procedural fleece/grid texture, keeping `head_keepout` and hands untouched).
     - Update `gt_erase_mask = clamp(gt_change_mask_outside_cloth, 0, 1)` to include the synthetic bulky sleeve/collar pixels!
   - Why this works: `FullResDecoupledTryOnUNet` is directly trained to output `erase_alpha = 1` over wide puffy dark/colored jacket sleeves and inpaint clean bare arms + room background matching `teacher`, instead of leaving jacket sleeves untouched around a narrow shirt!

### 2.3 Clean Supervision Masks & V3.0 Loss Suite (`train_student_v30.py`)
1. **Decomposed Ground-Truth Masks from `(person, teacher, garment)`**:
   - `gt_fabric`: Teacher dark-graphite + orange-logo shirt segmentation inside upper body (`[0, 1]`, tight `3x3` close, `3x3` feather).
   - `gt_fg_occ`: Foreground bare-arm/hand pixels crossing inside the warped shirt hull where `teacher` matches bare skin (`person` skin or Teacher bare arm) rather than graphite shirt (`pose_10ch[:, 8]` foreground arm prior refined by color difference from graphite tee).
   - `gt_erase`: Pixels **outside `gt_fabric`** where `|teacher - person|_mean > 0.065` (plus any online bulky-outerwear corruption mask), softly feathered (`3x3`), zeroed on `head_keepout`.
2. **Two-Phase Training Schedule (`Colab A100/H100 BF16`)**:
   - **Phase A (`20` epochs, Global TPS + Local Flow Alignment Warmup, `lr = 3e-4`)**:
     - Supervise `warped_rgb`, `warped_alpha`, and `warped_logo = grid_sample(logo_uv, sample_grid)` directly against `teacher`:
       - `2.0 * weighted_L1(warped_rgb, teacher, gt_fabric * (1 - gt_fg_occ))`
       - `6.0 * weighted_L1(warped_rgb, teacher, torch.maximum(warped_logo.detach(), teacher_logo))`
       - `1.5 * BCE(warped_logo.clamp(1e-4, 1-1e-4), teacher_logo)`
       - `1.5 * BCE(warped_alpha.clamp(1e-4, 1-1e-4), gt_fabric_full_hull)`
       - `0.05 * tv_loss(delta_tps_4x4) + 0.04 * |delta_local|.mean() + 0.50 * jacobian_folding_loss(sample_grid) + 0.25 * second_order_flow_smoothness(delta_local)`
     - **Gate check at end of Phase A**: Verify `IoU(warped_logo, teacher_logo) >= 0.65` on validation before starting Phase B!
   - **Phase B (`70` epochs, Joint End-to-End Decoupled Distillation, `CosineAnnealingLR` `2.5e-4 -> 1e-5`, flow `lr = 8e-5`)**:
     - `loss_l1 = 1.5 * L1(output_rgb, teacher) + 2.5 * weighted_L1(output_rgb, teacher, gt_fabric + gt_erase)`
     - `loss_inpaint = 3.0 * weighted_L1(erased_person, teacher, (1.0 - gt_fabric) * (gt_erase + boundary_ring))` (forces `i_inpaint` to cleanly erase collars/jackets into bare skin & background!)
     - `loss_logo = 5.0 * weighted_L1(shaded_cloth, teacher, torch.maximum(warped_logo.detach(), teacher_logo)) + 1.0 * BCE(warped_logo.clamp(1e-4, 1-1e-4), teacher_logo)`
     - `loss_grad = 1.2 * GradientEdgeLoss(output_rgb, teacher, 1.0 + 3.0 * teacher_logo + 2.0 * boundary_ring)`
     - `loss_lpips = 0.35 * LPIPS(output_rgb * 2 - 1, teacher * 2 - 1).mean()`
     - `loss_masks = 0.8 * BCE_with_logits(erase_logits, gt_erase) + 0.8 * BCE_with_logits(fg_occ_logits, gt_fg_occ) + 2.0 * weighted_mean(edit_alpha, head_keepout)`
     - `loss_bg_id = 1.5 * weighted_L1(output_rgb, person_rgb, (1.0 - gt_fabric - gt_erase - boundary_ring).clamp(0, 1))`
     - `loss_shade_reg = 0.15 * ((shading - 1.0).square() * gt_fabric).mean()` (keeps shading neutral around `1.0` unless Teacher has real 3D lighting folds)
     - `loss_temporal = 0.25 * temporal_jitter_loss(...)` on adjacent Flow video frames
     - **Drop or cap GAN at `0.005`** only if validation PSNR improves (do NOT let adversarial loss degrade validation PSNR/LPIPS).

---

## 3. Real-Time Chrome `>= 24–30 FPS` Full-Frame `16:9` Serving (`engine/realtime_server.py`, `dist/neural-stream.js`, `dist/neural-capture-worker.js`)

1. **Full-Frame `16:9` (`576x320`) Browser Capture & Compositing (`dist/neural-stream.js` & `dist/neural-capture-worker.js`)**:
   - Capture the **entire mirrored `16:9` video frame at `576x320`** (`0, 0, videoWidth, videoHeight` -> `576x320`). Keep `384x576` (`2:3`) only when input source is portrait (`videoHeight > videoWidth`).
   - **Stop GPU Starvation**: Throttle MediaPipe Pose inside `neural-capture-worker.js` to **`15 Hz` (`66 ms` min interval) at `256x144` resolution**, reusing/linearly extrapolating the latest 33 landmarks on intermediate video frames! This cuts Chrome WebGL GPU contention on Apple M5 by ~75%.
   - **Compact Binary Protocol (`VTON` v3 header)**:
     - Upstream (`Browser -> Python`): Send **3-channel RGB (`576 * 320 * 3 = 552,960 bytes`)** (or fast JPEG/WebP blob if faster, benchmark both on M5 Chrome; stripping unused upstream Alpha channel already saves 25% readback/copy bandwidth, and `maxInFlight = 2` pipelining eliminates idle round-trip bubbles!).
     - Downstream (`Python -> Browser`): Return **`576x320` RGBA `(edit_rgb, edit_alpha)`** (`737,280 bytes`) and composite it via `createImageBitmap` across the **full `1280x720` display canvas (`ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height)`)** over the live `30 FPS` mirrored webcam video!
     - Because `edit_alpha == 0` on face, hair, and background, the user's face and room stay at **native `1280x720` sharpness**, while `edit_alpha` seamlessly replaces wide shoulders/sleeves and renders the crisp T-shirt edge-to-edge across the full `1280x720` screen with **zero rectangular box**!
2. **Server-Side MPS Optimization (`engine/realtime_server.py`)**:
   - Warm up **both** `(320, 576)` (`16:9` live) and `(576, 384)` (`2:3` benchmark) shapes for `5` iterations each at server startup (`torch.mps.synchronize()`).
   - Remove redundant double queueing/lock serialization on frame decode: decode incoming RGB/landmarks outside `app.state.lock` and hold the GPU lock **only** around the `~16–20 ms` `engine.infer()` call so `maxInFlight = 2` overlaps WebSocket I/O with M5 MPS execution, pushing true `neural_e2e_fps` to **`>= 24–30 FPS`**!

---

## 4. Mandatory V3.0 Verification Gates & Zero-Loss Provenance (`artifacts_archive/v30/`)

1. **Zero-Loss Archiving**:
   - Keep `v10`, `v11`, `datasets/flow_v12_assets`, and `v20` 100% intact.
   - Store all V3.0 rescued datasets, synthetic/hard-case additions, calibration plots, Colab training logs/notebooks, `student_v30_best.safetensors`, `student_v30_fused_fp16.safetensors`, and evaluations under `artifacts_archive/v30/` and push branch `runs/v30-<UTC_TIMESTAMP>` to `https://github.com/Userwei0418/virtual-try-on-training` via Git LFS.
2. **Quantitative & Visual Gates (Do NOT Declare Completion Until All Pass)**:
   - **Pre-Flight Check (`v30/evaluations/preflight/`)**: `uv_prior_calibration_check.jpg` + Phase A `warped_logo` IoU `>= 0.65`.
   - **Held-Out Validation vs. Teacher**: `PSNR >= 26.5 dB`, `SSIM >= 0.90`, `LPIPS <= 0.09` (evaluate on both `2:3` validation pairs and `16:9` close-up validation crops!).
   - **6 Static Blind Poses (`front`, `side`, `arm`, `contrast`, `turn40`, `crossed`)**:
     - `6 / 6` visually approved (`overview.jpg` + `layers-*.jpg` inspected!): razor-sharp twin-mountain chest print at exact Teacher scale (zero blurry orange cloud!), red collar (`contrast`) and yellow sleeves (`turn40`) cleanly erased (`PSNR >= 22.5 dB` on both), foreground bare arms (`arm`, `crossed`) crisp in front of chest, `face_alpha == 0.000000`.
   - **Extreme Close-Up Bulky-Jacket Live-Frame Gate (`v30/evaluations/live_closeup_gate/`)**:
     - Run V3.0 full-frame `16:9` inference directly on the user's failure screenshot `/Users/zhouwei5/.codex/...` / copied into `v30/evaluations/live_closeup_gate/user_webcam_fleece_test.png` (or staged screenshot path) AND on `16:9` bulky-jacket close-up test frames! Verify visually: **zero `480px` rectangular crop box**, wide shoulders covered edge-to-edge, crisp twin-mountain print centered on chest with zero orange haze, and bulky fleece collar/sleeves cleanly replaced!
   - **Apple M5 & Chrome 720p Speed Gate**:
     - Standalone M5 FP16 (`576x320` & `384x576`): `model_p50 <= 24 ms`, `model_p95 <= 32 ms`.
     - Live Chrome `1280x720` (`16:9`): `display_fps >= 28 FPS` and **true `neural_e2e_fps >= 24 FPS`**.
