# Virtual Try-On V4.0 ("Best-Visual-Quality First") — Direct Few-Step Distilled `FASHN VTON v1.5` + `LiveMirror` 30 FPS Optical-Flow Mirror & Upgraded Pretrained `PFWarpTryOnV31`

## 0. Executive Architectural Decision ("哪个效果最好就行")

The user granted full architectural authority with one clear criterion: **maximize real-world webcam visual try-on realism above all else**, while preserving 100% of datasets, checkpoints, logs, and notebooks in `artifacts_archive/` and GitHub LFS (`Userwei0418/virtual-try-on-training`).

### Why Pure Small Student Networks Hit a Ceiling — And How V4.0 Reaches True SOTA Realism
Even with pretrained ImageNet + RAFT backbones, a ~15–25M single-pass CNN student (`PFWarpTryOnV31`) has lower generative skin/drape fidelity than **`FASHN VTON v1.5` (`972M` pixel-space MMDiT, `Apache-2.0`)**, which already achieves near-flawless photorealism on bulky jackets, popped collars, long sleeves, crossed arms, and 40° turns (`fashn-front.png`, `fashn-contrast.png`, `fashn-turn40.png`).

Therefore, **V4.0 ships a unified Dual-Tier Real-Time Engine (`LiveMirror` + Pretrained Student)** on `:8768` / `:8769`:

1. **Primary Best-Quality Mode (`fashn_livemirror` — DEFAULT UI MODE)**:
   - **Direct Base Model Reuse**: Runs **`FASHN VTON v1.5` (`972M`, `Apache-2.0`)** directly at runtime, accelerated **`10x–15x`** via a **Few-Step Trajectory / Consistency LoRA (`20 steps CFG=1.5 -> 3–4 steps CFG=1.0` with cached flat-lay garment conditioning)**!
   - **Zero-Lag `30 FPS` Display (`LiveMirror` Asynchronous Keyframe + Dense Optical Flow, arXiv:2611.30461)**:
     - The display loop NEVER waits for diffusion. Every `33 ms` (`30 FPS` at `1280x720` `16:9`), dense optical flow (`OpenCV DIS` ultrafast `< 4 ms` or `RAFT-Small` MPS) warps the latest `FASHN 1.5` try-on RGBA layer `(edit_rgb, edit_alpha)` from the keyframe's source camera frame $I_k$ to the current camera frame $I_t$ (using `PFWarpTryOnV31` for instant Frame-0 warm start before Keyframe 1 arrives!).
     - Every new `FASHN 1.5` keyframe enters smoothly through a **`5`-frame cross-fade** using a **fixed noise seed** so consecutive keyframes do not flicker.
     - Supports **both** local Apple M5 (`24 GB` unified memory `BF16/FP16` background keyframe worker) **and** an optional remote `--remote-gpu-url` fast Colab GPU worker.
2. **Instant Every-Frame Local Fallback Mode (`pretrained_v31`)**:
   - Keeps `PFWarpTryOnV31` (`selfie_multiclass_256x256` + `torchvision` `raft_small` + `resnet34` 64-ch FPN + `11x11` dilated `old_clothes` gate) as the instant `< 26 ms` Frame-0 initializer and 100%-offline high-FPS mode.

---

## 1. Direct Few-Step Distillation of `FASHN VTON v1.5` (`training/distill_fashn_lora.py`)

### 1.1 Caching Garment Conditioning & LoRA Adapters
- Cache `flat_garment` and `flat_garment_pose` once at initialization.
- Inject **LoRA adapters (`rank = 32, alpha = 32`, zero-init output projection)** into the linear attention & MLP layers of `tryon_model` (`float32` master parameters, `972M` base weights frozen).

### 1.2 Guidance + Step Distillation Objective (`20 Steps CFG -> 3–4 Steps CFG-Free`)
- **Reflow Straightening + `3–4` Step Unrolled Reconstruction Loss**:
  - Train single CFG-free velocity pass `model_lora(x_t, t, cond)` along $x_t = (1 - t) z_0 + t x_1$ (`t=0` noise to `t=1` clean pixels) against `(x_1 - z_0)`, plus `3/4`-step unrolled `L1 + 0.35 * LPIPS + 2.5 * weighted_L1(logo_plus_garment)`.
  - **Acceptance Gate**: `PSNR >= 28.5 dB`, `SSIM >= 0.92`, `LPIPS <= 0.055`, and `6/6` visually crisp blind poses + `16:9` close-up frames!

---

## 2. Full-Frame `16:9` Wide-Person Framing & `LiveMirror` `30 FPS` Optical-Flow Compositor (`engine/livemirror_engine.py` & `dist/`)

- Fit wide `16:9` person ROI into `FASHN` canvas via edge-padded `fit_canvas` (NEVER clipping wide shoulders or puffy sleeves on `1280x720`!), unpad back to `16:9`, and composite cleanly through feathered semantic `clothes_old U clothes_new` matte with `face_hair_keepout` (`zero` rectangular box, native `1280x720` face & room sharpness).
- Run `30 FPS` `DIS` optical-flow tracking (`< 4 ms` CPU) + `5`-frame cross-fade + fixed session noise seed.

---

## 3. Immediate Milestone-1 Execution Override (Authorized by User 2026-12-06T23:39+08:00 — Unblock Stage 2 Training NOW!)

Because `H100/A100` stock is intermittently returning `503` and strict double-reviewed Stage 1 QC (`~32%` pass rate) has already produced **`994+` ultra-clean deterministic real-person training pairs + `58+` validation pairs** (`+ ~178` rescued Flow pairs), **DO NOT stall Stage 2 waiting for `3,000` pairs (`40+ hours` on T4)**. Execute **V4.0 Milestone-1 Training & Live Cutover IMMEDIATELY** with the following exact overrides:

1. **Lower Milestone-1 Pair Gate from `3000` to `950` (`>= 950` Verified Real-Person Training Pairs)**:
   - Update `MIN_REAL = 950` in `training/distill_fashn_lora.py`, `MIN_REAL_TRAIN = 950` in `training/train_student_v31.py`, and `"distinct_qc_approved_real_training_pairs": real >= 950` in `engine/verify_release_v40.py`.
   - Finish collecting/archiving ONLY the currently running in-flight Stage 1 mini-batches (`3,137–3,184` on Kaggle and `3,185–3,232` on Colab T4) cleanly without losing a single file, then **pause further Stage 1 labeling** and **start Stage 2 training (`Fast-LoRA` + `PFWarpTryOnV31`) immediately**! (Remaining Stage 1 expansion to `3,000` pairs moves to Milestone-2 async background *after* V4.0 Milestone-1 is live on `:8768` / `:8769`.)

2. **Enable Native `FP16 + GradScaler` Support Alongside `BF16` (`A100 / H100 / L4 / T4 / Kaggle 2xT4`)**:
   - **`training/fashn_v15.py:61`**: Change `torch.bfloat16 if self.device.type == "cuda"` to check `torch.cuda.is_bf16_supported(including_emulation=False)` — on Turing `T4`, use native Tensor Core **`torch.float16`** (already proven `51.02 dB PSNR` vs A100 BF16 at `3.54 GiB` VRAM!), NOT software-emulated BF16!
   - **`training/distill_fashn_lora.py`**: Add `torch.amp.GradScaler("cuda", enabled=(runtime.dtype == torch.float16))` around backward/unscale/clip/step (`LoRALinear` master `up/down` weights are already `float32`!). Try requesting `H100 / A100 / L4` once first; if `503`, run `distill_fashn_lora.py` immediately on **Colab `T4` (`FP16`, `checkpoint_blocks=True`, `1,500–2,500` steps with validation every `250` steps)** or **Kaggle `2x T4`**!
   - **`training/train_student_v31.py` & `training/colab_v31.py`**: Remove `raise RuntimeError("Stage 2 requires native CUDA BF16")` and `Expected an H100 or A100`; auto-select `torch.bfloat16` when `torch.cuda.is_bf16_supported(including_emulation=False)` else `torch.float16` + `torch.amp.GradScaler("cuda")`. Run `PFWarpTryOnV31` (`45–60` epochs on the `994+` real + `178` Flow pairs) **in parallel on Kaggle `2x T4`** while Colab runs `distill_fashn_lora.py` (or sequentially on the fastest assigned GPU) to cut wall-clock time in half!
   - **Provenance Gate Check (`train_student_v31.py:121` & `verify_release_v40.py:60`)**: Resolve `correspondence.checkpoint_terms_verified` properly (verify `Raft_Small_Weights.C_T_V2` FlyingChairs/FlyingThings3D terms or switch/document the correspondence initialization cleanly) so `verify_release_v40.py` does not self-deadlock on a hardcoded `False` flag!

3. **Polish Chrome `720p` Min-5s Window (`>= 24 FPS` Steady-State) & Hot-Reload `:8768` / `:8769`**:
   - Ensure steady-state measurement in `bench_chrome.py` / `livemirror_engine.py` eliminates the 5s dip (`16.6–20.6 FPS` -> `>= 24 FPS`), visually audit all `6` static blind poses + `2` real `1280x720` close-ups (`normal_indoor_shirt` and `wide_outerwear`) + `90`-frame motion clip in **both** `fashn_livemirror` and `neural` (`V3.1`) modes, archive 100% of weights/logs/evaluations to `artifacts_archive/` + GitHub LFS, release all cloud GPUs, and **hot-reload `:8768` and `:8769` onto V4.0** so the user can test live immediately!
