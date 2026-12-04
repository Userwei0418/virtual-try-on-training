# Neural Real-Time Virtual Try-On: Teacher-Student Distillation & Architecture Spec (`v1.0`)

## 1. Visual Audit & Problem Formulation
1. **Current WebGL Baseline Failure (`dist/geometry.js`, `dist/render.js`)**:
   - Uses a `9x7` 2D affine grid without inpainting/erasing the person's existing clothing, leaving the original collar, sleeves, and lower torso exposed while producing semi-transparent ghosting on raised arms (`mirror-front.png`, `mirror-side.png`, `mirror-arm.png`).
2. **Teacher Model Validation (`FASHN VTON v1.5`, [Hugging Face](https://huggingface.co/fashn-ai/fashn-vton-1.5))**:
   - Tested at `576x864` (`bfloat16`, `segmentation_free=True`, 30 steps) on Colab L4 (`fashn-front.png`, `fashn-side.png`, `fashn-arm.png`).
   - **Visual Verdict**: Near-flawless photorealism—completely removes the underlying blue shirt, reconstructs realistic neck/shoulder seams and 3D torso folds, preserves the twin-mountain chest graphic under 35° yaw, and cleanly composites the raised bare forearm with contact shadows.
   - **Latency Bottleneck**: `26.90s` per frame on L4 (`~3–5s` on H100 at 20–30 steps), which is ~800× slower than real-time 30 FPS (`33ms`).

---

## 2. Target Architecture: Dual-Stage Parser-Free Appearance-Flow + Synthesis Student (`PF-WarpTryOn-Lite`)

To achieve **Decart-grade visual quality at 25–30 FPS on local Apple M5 (24GB MPS)** using **Google AI Ultra Colab H100** for training, we distill `FASHN VTON v1.5` (Teacher) into a single-pass, parser-free, garment-conditioned feed-forward neural network (`PF-WarpTryOn-Lite`) with **zero runtime human-parsing latency** and **explicit high-frequency logo/texture preservation**.

### 2.1 Why Dual-Branch (Dense Flow Warp + UNet Inpainting/Shading Generator)?
A naive image-to-image UNet blurs chest logos, text, and fine knit textures. Conversely, pure geometric warping cannot erase the original shirt collar/sleeves or synthesize realistic 3D shading and arm occlusions. Our Student architecture combines both in a single `<25ms` forward pass at `384x576` (upscaled with guided edge-aware detail transfer to `576x864` / `720p`):

1. **Inputs (Concatenated / Conditioned)**:
   - $I_p \in \mathbb{R}^{3 \times H \times W}$: Cropped upper-body person frame from webcam (stabilized bounding box derived from smoothed torso keypoints, padded with aspect ratio `2:3`, e.g., `384x576`).
   - $P_p \in \mathbb{R}^{K \times H \times W}$: Pose heatmap / skeletal limb affinity maps ($K=9$ channels: torso quad, left/right upper arm, left/right forearm, neck/head, hip line, yaw scalar map, foreground-arm depth map) rasterized directly from MediaPipe 33 landmarks—**fast, deterministic, `<1ms`**.
   - $I_g \in \mathbb{R}^{4 \times H \times W}$: Canonical RGBA flat-lay target garment image (`garment.png`).

2. **Module A — Multi-Scale Pyramidal Appearance Flow Estimator (`FlowNet-Lite`)**:
   - Dual lightweight ConvNeXt-Tiny / MobileNetV3-style encoders extract 4-scale feature pyramids $\{F_p^l\}_{l=1}^4$ from $[I_p, P_p]$ and $\{F_g^l\}_{l=1}^4$ from $I_g$.
   - Coarse-to-fine correlation + flow refinement heads predict dense 2D sampling flow fields $\mathcal{W}^l \in \mathbb{R}^{2 \times H_l \times W_l}$ and an initial garment visibility/occlusion alpha map $M_{vis} \in [0,1]^{1 \times H \times W}$.
   - **Bilinear Grid Sample (`torch.nn.functional.grid_sample`)** warps the **high-resolution RGBA garment $I_g$** directly using $\mathcal{W}^1$ to obtain $I_g^{warp}$ and $A_g^{warp}$. This guarantees **razor-sharp chest prints/logos** without generative hallucination.

3. **Module B — Residual Erase-and-Shade Try-On Generator (`TryOnResUNet`)**:
   - Shallow-wide ResUNet with Depthwise-Separable + GroupNorm + SiLU blocks and Cross-Channel Squeeze-Excitation (`base_channels=48`, 4 downsamples, `~8.5M` params total).
   - Input tensor: $\text{Concat}(I_p, P_p, I_g^{warp}, A_g^{warp}, M_{vis})$ (`3 + 9 + 3 + 1 + 1 = 17` channels).
   - Outputs **3 heads** simultaneously:
     1. $I_{gen} \in [0,1]^{3 \times H \times W}$: Synthesized shaded torso, collar, neck skin inpainting (where old shirt exceeded new shirt), and contact shadows under arms.
     2. $\alpha_{comp} \in [0,1]^{1 \times H \times W}$: Sub-pixel composition mask blending the warped high-frequency garment texture $I_g^{warp}$ with $I_{gen}$ so logos remain crisp while seams, folds, and lighting come from $I_{gen}$:
        $$\hat{I}_{tryon\_crop} = \alpha_{roi} \cdot \Big( \alpha_{comp} \odot (I_g^{warp} \odot S_{shade}) + (1 - \alpha_{comp}) \odot I_{gen} \Big) + (1 - \alpha_{roi}) \cdot I_p$$
        where $S_{shade} \in [0.5, 1.5]^{3 \times H \times W}$ is a predicted multiplicative + additive shading map transferred onto the warped garment, and $\alpha_{roi} \in [0,1]^{1 \times H \times W}$ strictly preserves background, face, hair, trousers, and foreground occluding hands/arms identically to $I_p$ (zero background drift or face distortion!).

4. **Module C — Temporal Optical-Flow EMA Stabilization (Inference-Time Zero-Flicker)**:
   - During live 30 FPS camera streaming on Apple M5, cache previous frame's flow $\mathcal{W}_{t-1}$ and shading $S_{t-1}$, applying adaptive motion-gated exponential smoothing ($\beta = \text{clamp}(\|\Delta \text{pose}\| / \tau, 0.35, 0.92)$) so stationary poses have zero shimmer and fast turns have zero lag.

---

## 3. Colab H100 Data Factory: High-Diversity Pseudo-Paired Dataset Generation

Because `FASHN VTON v1.5` runs natively in `segmentation_free=True` pixel space and excels on flat-lay garments, we use **Colab H100 (80GB BF16)** to synthesize a high-coverage, multi-identity, multi-angle, multi-occlusion paired dataset `(I_p, P_p, I_g) -> I_teacher`:

### 3.1 Source Person Frame Pool (`600–1,000` Diverse Frames + Augmentations -> `~4,000` Training Pairs)
To avoid overfitting to a single synthetic person or background and ensure real webcam generalization:
1. **diverse real-world upper-body frames + continuous pose sweeps**:
   - Combine open-licensed real human upper-body video/image sequences (e.g., public permissive portrait/pose datasets such as VITON-HD / DressCode test-style upper-body crops or permissive Pexels/CC0 webcam-like upper-body clips covering diverse genders, body builds, skin tones, indoor lighting, and existing clothing types: crew-neck, hoodie, collared shirt, long-sleeve, contrasting bright/dark colors) **PLUS** synthetic multi-angle pose sweeps.
   - Must explicitly cover 6 motion regimes:
     1. Frontal neutral & breathing/micro-shifts (`0°` yaw)
     2. Continuous torso yaw (`-45°` to `+45°`)
     3. Single & double bare-arm chest crossing / shoulder touch / face touch (foreground arm occlusion)
     4. Long-sleeve / contrasting-color original tops (testing complete collar & sleeve erasure!)
     5. Raised arms / elbow abduction (`0°` to `75°` shoulder angle, testing armpit & sleeve stretch)
     6. Variable camera distance & indoor warm/cool/side lighting.
2. **Multi-Garment Conditioning (Optional Bonus for Generalization)**:
   - Primary focus: ultra-high fidelity on our target garment (`field-tee-photo.png`) **plus 3–5 diverse flat-lay T-shirts/tops** (light, patterned, graphic logo, contrasting trim) during training so the network learns genuine garment-conditioned warping rather than memorizing one shirt, then run a final 15-minute **Garment-Specific High-Frequency Polish Fine-Tune** on `field-tee-photo.png` (and allow drop-in 10-min LoRA/adapter tuning for any new SKU!).

### 3.2 H100 Teacher Acceleration & Quality Filtering
- On **Colab H100**, load `FASHN VTON v1.5` in `torch.bfloat16` with `torch.compile(mode="reduce-overhead")` and batched inference (`batch_size=8` or `12`, `num_timesteps=20` Euler/Flow steps — verify `20` vs `30` steps LPIPS `< 0.02` first; on H100, 800–1,200 pairs take only **~20–35 minutes** and `< 25` compute units!).
- **Automated Teacher QC Filter**:
  - Extract MediaPipe Pose on both $I_p$ and $I_{teacher}$: reject any pair where wrist/elbow/face keypoint drift exceeds threshold or face region PSNR `< 28 dB` (ensuring Teacher didn't hallucinate extra fingers or alter identity).
  - Compute **Difference-Guided ROI Mask** $M_{change}^* = \text{dilate}(\|I_{teacher} - I_p\|_1 > \tau)$ combined with face/background protection so $\alpha_{roi}$ has clean supervision!

---

## 4. Loss Functions & Two-Phase Training Curriculum (Colab H100)

### Phase A: Dense Flow Warmup (`15 epochs`)
Train `FlowNet-Lite` so $I_g^{warp}$ aligns tightly with the garment region in $I_{teacher}$:
- $\mathcal{L}_{warp} = \| M_{garment}^* \odot (I_g^{warp} - I_{teacher}) \|_1 + 0.5 \cdot \text{LPIPS}(M_{garment}^* \odot I_g^{warp}, M_{garment}^* \odot I_{teacher})$
- $\mathcal{L}_{tv\_sec} = \mathcal{L}_{\text{second-order-smooth}}(\mathcal{W})$ (second-order flow smoothness penalty so logos warp smoothly along 3D surface curvature without local grid folding/tearing!).

### Phase B: Joint End-to-End Photorealistic & Adversarial Training (`60 epochs`)
Unfreeze `FlowNet-Lite` (0.2× LR) + `TryOnResUNet` (1.0× LR) + Multi-Scale PatchGAN Discriminator $D$:
1. **Pixel & Structural Reconstruction**: $\lambda_1 \|\hat{I} - I_{teacher}\|_1 + \lambda_{grad} \|\nabla \hat{I} - \nabla I_{teacher}\|_1$ (sharp seams, ribbed collar, and arm occlusion boundaries).
2. **Perceptual Fidelity**: $\lambda_{lpips} \text{LPIPS}_{VGG}(\hat{I}, I_{teacher})$ (fabric drape realism).
3. **High-Frequency Graphic / Logo Lock Loss**: Weight chest-print region $3\times$ higher in $\mathcal{L}_1 + \mathcal{L}_{grad}$ using garment UV chest mask warped by $\mathcal{W}^1$.
4. **Identity & Background Preservation Loss**: $\lambda_{id} \| (1 - M_{change}^*) \odot (\hat{I} - I_p) \|_1 + \lambda_{\alpha} \text{BCE}(\alpha_{roi}, M_{change}^*)$.
5. **Shift-Consistency / Temporal Jitter Augmentation Loss**: Apply random affine micro-jitters ($\pm 3\text{px}$, $\pm 1.5^\circ$ rotation) to $I_p$ during training and enforce warp-aligned output consistency $\|\hat{I}(T(I_p)) - T(\hat{I}(I_p))\|_1$ so live camera output never flickers!
6. **Hinge PatchGAN Loss**: $\lambda_{gan} \mathcal{L}_{adv}(\hat{I}, I_{teacher})$ (activated after epoch 15, weight `0.05`) to eliminate UNet smoothness and keep cotton knit micro-texture crisp.

---

## 5. Local Apple M5 Real-Time Engine (`mps` FP16 + Zero-Copy WebSocket/Shared Canvas)

Instead of squeezing neural networks into CPU/WebGL shaders in Chrome:
1. Build a lightweight local Python inference daemon (`engine/realtime_server.py`, managed via `uv` with PyTorch `mps` FP16 on Apple M5 24GB RAM).
2. **End-to-End Frame Budget (`< 30 ms` -> `30+ FPS`)**:
   - Browser captures webcam `720p`, runs existing worker MediaPipe Pose (`< 4ms` async) or sends JPEG/raw crop (`384x576`) + 33 landmarks over local loopback WebSocket (`ws://127.0.0.1:8769/ws`, `< 1.5ms` on `lo0`).
   - Apple M5 MPS executes `PF-WarpTryOn-Lite` in `float16` (`torch.inference_mode()`): target `< 14ms` per frame!
   - Composites seamlessly back into the `720p` camera frame using the soft $\alpha_{roi}$ boundary feathering and streams back to Chrome canvas with live toggleable comparison (**Raw Camera | Old 2D Mesh | Neural Real-Time VTON**).

---

## 6. Strict Acceptance Gates (Definition of Done for Verification)

Codex must verify all 4 gates before declaring completion:
1. **Benchmark Visual Parity Gate**: On the held-out 3 benchmark poses (`front.png`, `side.png`, `arm.png`) + **3 brand-new unseen real/test poses** (including contrasting bright/collared original shirt + steep 40° turn + crossed arms), `PF-WarpTryOn-Lite` must achieve:
   - Complete erasure of the original shirt collar/sleeves (`0` visible blue undershirt halo).
   - Crisp, undeformed rust-orange twin-mountain logo with natural 3D perspective compression on `side.png`.
   - Clean, non-ghosted bare forearm & fingers on `arm.png` (`0` semi-transparent dark stain over skin).
   - Quantitative metrics vs `FASHN VTON 1.5` Teacher on held-out validation set: **PSNR $\ge 27.5\text{ dB}$, SSIM $\ge 0.91$, LPIPS $\le 0.065$**.
2. **Apple M5 Real-Time Latency Gate**: Measured steady-state inference on local Apple M5 (`mps` FP16) $\le 33\text{ ms/frame}$ (**$\ge 30\text{ FPS}$** model throughput, **$\ge 24\text{ FPS}$** end-to-end browser webcam roundtrip).
3. **Temporal Stability Gate**: Evaluate on a 90-frame continuous motion test clip (turn left -> center -> turn right -> raise arm across chest): temporal warping error $E_{warp}$ at least **3× lower** than frame-independent baseline with zero visible collar popping.
4. **Commercial-Clean Runtime Gate**: Inference stack (`PF-WarpTryOn-Lite` + MediaPipe Pose + PyTorch) uses **100% permissive Apache-2.0 / BSD / MIT runtime components** (no SegFormer or non-commercial CatVTON weights in the deployed student pipeline).
