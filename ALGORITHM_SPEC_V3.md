# PF-WarpTryOn V3.1 — Pretrained Backbone Fine-Tuning, Semantic Human Parsing & 3,500+ Pair Data Scaling Spec

## 0. Architectural Reckoning: Why V1.1 & V2.0 Failed Even Without Bulky Outerwear

User live testing without the thick fleece jacket confirmed V2.0 (`bdfd744`, `val PSNR 21.44 dB`, `LPIPS 0.267`) still fits poorly and looks synthetic. Beyond the `480x720` (`2:3`) crop bug and `i_gen` chest fog, **two deeper machine-learning root causes** held back quality:

1. **Zero Pretrained Visual Priors (Training a `~2.8M` ConvNet From 100% Random Weights)**:
   - Both `PoseAnchoredFlowNet` and `FullResSkipTryOnUNet` initialized every `Conv2d` from random Kaiming noise and only saw `10` stick-figure Gaussian skeleton lines (`pose_10ch`) — **zero pixel-level semantic segmentation** of where the user's real collar, sleeves, bare neck/arm skin, hair, or torso contour actually sit, and **zero pretrained image features** for skin tones, fabric folds, or indoor room lighting.
2. **Severe Dataset Scarcity (`264` Training Pairs vs. `3,000–10,000+` Needed)**:
   - V2.0 trained on just `264` pairs (`15%` synthetic CG mannequins) after legacy `qc()` discarded `447 / 504` Flow frames. Asking a randomly initialized network to learn human parsing + 3D cloth warping + skin/background inpainting from `264` images guarantees underfitting and paste-like artifacts on real webcams.

**HARD MANDATE FOR V3.1: DO NOT TRAIN RANDOMLY INITIALIZED BACKBONES FROM SCRATCH, AND DO NOT TRAIN ON `< 3,000` PAIRS.** Every perception, correspondence, and synthesis module MUST load mature, permissively licensed (`Apache-2.0` / `BSD-3-Clause` / `MIT`) pretrained weights and fine-tune on **`3,000–4,500+` real-person FASHN-labeled pairs**.

*(Note on Screenshot Attachment: The user's `1280x720` fleece webcam screenshot was pasted directly from clipboard into Gemini chat rather than saved on disk. Do NOT block waiting on `request_user_input_async` for that filename — validate using real `16:9` `1280x720` webcam/close-up portraits including wide-shoulder outerwear and normal indoor T-shirts/shirts.)*

---

## 1. Mandatory Pretrained Multi-Model Architecture (`PFWarpTryOnV31-Pretrained`)

### 1.1 Pretrained 6-Class Human & Clothing Semantic Parser (`MediaPipe selfie_multiclass_256x256`, `Apache-2.0`)
- Bundle and run Google's official pretrained **`selfie_multiclass_256x256.tflite`** (`https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite`, `Apache-2.0`, `16.4 MB`):
  - Outputs 6 calibrated semantic probability maps in `< 2.5 ms`:
    - `0: background`
    - `1: hair`
    - `2: body_skin` (neck, collarbone, bare arms/wrists!)
    - `3: face_skin`
    - `4: clothes` (exact pixel silhouette of whatever T-shirt, shirt, hoodie, or jacket the user is currently wearing!)
    - `5: accessories`
- **Why this transforms try-on quality immediately**:
  - Instead of guessing body & sleeve contours from 10 skeleton lines, the model receives **exact pixel-level `clothes`, `body_skin`, `face_skin`, `hair`, and `background` masks** on every frame (`train` and `live`)!
  - Exact identity protection (`face_skin + hair`) becomes pixel-accurate rather than an approximate ellipse (`head_keepout = clamp(face_skin + hair, 0, 1)` above collar).
  - Old-clothing erasure (`erase_alpha`) knows the **exact outer boundary of `clothes`** (whether a thin T-shirt collar, long sleeve, or puffy fleece jacket!).
  - *(Strict License Rule: Do NOT use `fashn-human-parser` / NVIDIA SegFormer at runtime because SegFormer weights carry non-commercial restrictions; `selfie_multiclass_256x256.tflite` is `Apache-2.0`.)*

### 1.2 Pretrained Optical Flow & Garment Alignment (`torchvision` `RAFT-Small` Pretrained + Calibrated TPS, `BSD-3-Clause`)
1. **Outer-Garment-Calibrated `compute_uv_prior_torch` + `4x4` Global TPS Head**:
   - Fix `compute_uv_prior_torch` so torso width scales from **outer shoulder span (`±0.64 * span` top, `±0.60 * span` hem, foreshortened by `cos_yaw`)** — NEVER from internal `±0.39 * span` pelvic hip sockets — and handle off-screen `nose` (`vis < 0.25`) cleanly on close-up webcams. Run `calibrate_uv_prior` on Teacher pairs before Stage 2 to verify Step-0 logo/fabric alignment.
2. **Pretrained `RAFT-Small` Correspondence Encoder & GRU Refiner (`torchvision.models.optical_flow.raft_small(weights=Raft_Small_Weights.DEFAULT)`, `BSD-3-Clause`)**:
   - Initialize the dense warp estimator directly from **pretrained `raft_small`** (`fnet` feature encoder, `cnet` context encoder, and `update_block` with `iters=4` fast recurrent correlation updates at `1/8` resolution + learned convex `8x` upsampling mask!):
     - `image1` to `fnet`: `coarse_warp_rgb` (`3` ch, normalized `[-1, 1]`, where flat-lay garment + `4x4` TPS is already coarsely placed onto the torso!).
     - `image2` to `fnet` & `cnet`: person/body target representation (adapt first conv or add a zero-init 1x1 adapter fusing `person_rgb (3) + pose_10ch (10) + human_parse_6ch (6)` into `cnet` while preserving pretrained RGB weights on the first 3 channels!).
     - Because `RAFT-Small` is pretrained on millions of dense optical-flow pairs with all-pairs 4D correlation volumes, it aligns silhouette edges and chest curvature accurately instead of collapsing on solid-color knit fabric!

### 1.3 Pretrained ImageNet Encoder-Decoder Synthesis (`torchvision` `ConvNeXt-Tiny` / `ResNet34` / `MobileNetV3-Large`, `BSD-3-Clause`) + Strict Texture-Shading Decoupling
1. **Pretrained Synthesis Encoder**:
   - Replace the from-scratch `TryOnResUNet` encoder with a **pretrained `torchvision` backbone** (`convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)` or `resnet34(weights=ResNet34_Weights.DEFAULT)` if M5 latency budget requires `<= 25 ms` total alongside `raft_small` — benchmark both on Apple M5 FP16 `576x320` first and pick the strongest pretrained backbone keeping total `PFWarpTryOnV31` M5 FP16 `p50 <= 25 ms`!).
   - Inflate stem `Conv2d` from `3` channels to `3 + 10 (pose) + 6 (human_parse) + 4 (warped_rgba) + 1 (border_ring) = 24` channels by **copying the pretrained ImageNet RGB weights into channels `0:3`** and initializing extra conditioning channels to small/zero weights (`std=1e-3`) so pretrained visual features are 100% preserved at Step 0!
   - Attach FPN/UNet lateral skip connections + full-resolution shallow boundary refinement stem (`hr_stem`).
2. **Strict Texture-Shading Decoupling Law (Zero Blurry Orange Cloud)**:
   - **Never blend `i_inpaint` inside visible garment fabric!**
   - `shading`: predicted from the `1/8` decoder stage and smoothly upsampled (`[0.52, 1.40]`), so it renders realistic 3D chest folds and ambient lighting **without ever hallucinating fake logos or smearing sharp prints**.
   - `shaded_cloth = (warped_rgb * shading + seam_trim * border_ring).clamp(0.0, 1.0)`
   - `cloth_mask = warped_alpha * (1.0 - fg_occ) * (1.0 - head_keepout)`
   - `erase_mask = erase_alpha * (1.0 - head_keepout)` (guided directly by `human_parse["clothes"]` outside `cloth_mask`!)
   - `erased_person = torch.lerp(person_rgb, i_inpaint, erase_mask)`
   - `output_rgb = torch.lerp(erased_person, shaded_cloth, cloth_mask)`

### 1.4 Zero-Crop Full-Frame `16:9` (`576x320`) Live Webcam Inference
- Eliminate the `480x720` (`2:3`) `videoCrop` sub-box on `1280x720` (`16:9`) webcams completely!
- Run `selfie_multiclass_256x256` (`15–20 Hz` in worker alongside `15 Hz` MediaPipe Pose) and `PFWarpTryOnV31` across the **full `16:9` frame (`576x320`)**, compositing `(edit_rgb, edit_alpha)` across `(0, 0, 1280, 720)` so face & background remain native `1280x720` crisp while wide shoulders and sleeves are covered edge-to-edge with **zero rectangular cutout box**. Support `384x576` (`2:3`) seamlessly for the 6 static blind benchmarks.

---

## 2. Scaling Real-World Training Data `10x` (`264 -> 3,500+` Permissive Real-Person Pairs on Colab H100/A100)

Small datasets (`264` pairs) cannot train robust skin/collar inpainting or multi-pose warping even with pretrained backbones. Scale Stage 1 to **`3,000–4,500` real-person FASHN-labeled pairs** (`0%` MakeHuman CG in Stage 2!):

1. **Step 1 — Rescue Clean Already-Diffused Flow Pairs (`~360–400` pairs at Zero GPU Cost)**:
   - Run `qc_v30` over `artifacts_archive/v20/datasets/rejected_qc/` (allowing wrist/sleeve pixel change during long-sleeve erasure, `<= 0.28` elbow shift, and close-up framing with off-screen nose/hips while checking visible-face PSNR `>= 23 dB` and outer-background PSNR `>= 22 dB`). Preserve `v20` untouched and copy rescued pairs to `artifacts_archive/v30/datasets/`.
2. **Step 2 — Harvest `3,000+` Diverse Real-World Permissive Human Portraits/Frames (`CC0 / CC-BY / Apache-2.0`)**:
   - Curate **`3,000–4,000` real-world upper-body / indoor / desk-webcam / street-portrait human images** from **strictly permissive open datasets** (e.g., `COCO 2017` / `COCO-WholeBody` CC-BY-4.0 flickr-permissive or `OpenImages V7` CC-BY-2.0 human portraits + `Unsplash Lite` / `Pexels` / `Flow` — strictly **excluding** `VITON-HD` and `DressCode` which are `CC BY-NC` non-commercial, and **excluding** `blind_test_6` via perceptual hash + SHA-256 deduplication!).
   - Filter automatically with MediaPipe Pose + `selfie_multiclass_256x256` so every candidate has:
     - Single clear foreground person with visible shoulders (`span_x ∈ [0.18, 0.85]`),
     - Diverse real clothing (`T-shirts`, `button-down shirts`, `polos`, `sweaters`, `hoodies`, `jackets`), diverse body types, skin tones, indoor rooms, angles (`frontal`, `3/4 turn`, `crossed/raised arms`, `desk close-ups`).
3. **Step 3 — Fast Sharded/Batched `FASHN VTON v1.5` Teacher Labeling on Colab H100/A100 (`BF16`, `torch.compile`, `16–20` steps)**:
   - With `2,466.88` Colab CUs available, run batched `FASHN VTON v1.5` (`batch_size = 12–16` on A100-80GB / H100, `16–20` Euler steps verified `LPIPS < 0.025` vs 30 steps) — labeling `3,000` frames takes **~35–50 minutes (~8–15 CUs)**!
   - Precompute and save `(person, teacher, pose33.npy, parse6.npz, gt_fabric.png, gt_erase.png, gt_fg_occ.png)` and commit the full dataset + manifest + SHA-256 provenance to `artifacts_archive/v30/datasets/` and GitHub LFS (`Userwei0418/virtual-try-on-training`, branch `runs/v31-<UTC>`).
4. **Step 4 — Stage 2 Pretrained Fine-Tuning (`50%` `2:3` `384x576` + `50%` `16:9` `576x320` Multi-Scale Close-Ups)**:
   - Use differential learning rates (`lr_pretrained_backbone = 6e-5`, `lr_raft = 8e-5`, `lr_heads_and_decoder = 2.5e-4`, `AdamW`, EMA `0.999`) so pretrained ImageNet + RAFT representations adapt smoothly without catastrophic forgetting!
   - Train with `45%` laptop desk close-ups (`span_x ∈ [0.40, 0.86]`, including chin-only crops) and `p = 0.35` bulky-sleeve/collar augmentation.

---

## 3. Acceptance Gates (All Must Pass Before Declaring Completion)
1. **Zero From-Scratch Backbones**: Verify in `model_provenance.json` that semantic parser (`selfie_multiclass_256x256`), dense warper (`raft_small`), and synthesis encoder (`convnext_tiny` / `resnet34`) all initialize from verified permissive pretrained checkpoints.
2. **Dataset Scale Gate**: `>= 3,000` real-person QC-passed training pairs (`0%` CG mannequins in Stage 2 main training), archived locally + Git LFS (`runs/v31-<UTC>`), with all prior `v10/v11/flow_v12/v20` artifacts intact and Colab GPU released immediately upon completion.
3. **Visual & Metric Gate**:
   - Held-out validation vs. Teacher (both `2:3` and `16:9` close-ups): `PSNR >= 26.8 dB`, `SSIM >= 0.905`, `LPIPS <= 0.085`.
   - `6 / 6` static blind poses (`front`, `side`, `arm`, `contrast`, `turn40`, `crossed`) visually crisp: exact-scale twin-mountain chest print, zero blurry orange cloud, clean erasure of red collar (`contrast`) & yellow sleeves (`turn40`), crisp foreground bare arms (`arm`, `crossed`), `face_alpha == 0`.
   - Full-frame `1280x720` (`16:9`) close-up webcam gate (both normal T-shirt/shirt AND wide outerwear): **zero `480px` rectangular crop box**, natural shoulder/collar fit across full `1280px` width.
4. **Apple M5 & Chrome Speed Gate**:
   - M5 FP16 (`576x320`): `model_p50 <= 26 ms`, `model_p95 <= 34 ms`; Chrome `1280x720` `display_fps >= 28 FPS`, `neural_e2e_fps >= 24 FPS`.
