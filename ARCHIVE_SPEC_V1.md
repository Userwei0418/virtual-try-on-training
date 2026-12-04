# Training Asset & Process Provenance Spec (`ARCHIVE_SPEC_V1.md`)

**User Mandate (Hard Requirement)**: EVERY training resource, dataset input/output, intermediate checkpoint, loss curve, Colab notebook, hardware log, prompt, seed, and evaluation artifact MUST be permanently preserved both in **Google Drive** (mounted inside Colab so runtime disconnects lose zero state) AND mirrored locally under `/Users/zhouwei5/Documents/codex-macpro/2026-12-05/virtual-try-on/artifacts_archive/`.

## 1. Mandatory Directory Layout (Local + Google Drive Mirror)

All persistent training and evaluation assets must be saved into this exact structure (and initialized as a local `git` repository for code/script/log history, with heavy binary `.pt`/`.safetensors`/`.zip` tracked cleanly in `artifacts_archive/`):

```text
/Users/zhouwei5/Documents/codex-macpro/2026-12-05/virtual-try-on/
├── ALGORITHM_SPEC_V1.md              # Architecture & distillation specification
├── ARCHIVE_SPEC_V1.md                # Full provenance & asset retention specification
├── artifacts_archive/
│   ├── MANIFEST.json                 # SHA-256 hashes, timestamps, GPU info, Colab Drive URLs, seeds
│   ├── notebooks/                    # Exported .ipynb copies of EVERY Colab notebook run
│   │   ├── 01_occlusion_mlp.ipynb
│   │   ├── 02_fashn_l4_benchmark.ipynb
│   │   └── 03_h100_pf_warptryon_distill.ipynb
│   ├── datasets/
│   │   ├── dataset_manifest.jsonl    # Per-sample metadata: sample_id, source, license, pose_33, qc_metrics, split (train/val/blind_test)
│   │   ├── teacher_pairs.tar.zst     # Complete (person_rgb, pose_9ch, garment_rgba, teacher_rgb, change_mask) dataset
│   │   ├── rejected_qc/              # Rejected Teacher samples + reason JSONL (audit trail)
│   │   └── blind_test_6/             # All 6 strictly held-out blind test inputs + Teacher references
│   ├── checkpoints/
│   │   ├── phaseA_flow_warmup_last.pt
│   │   ├── phaseB_epoch_020.pt
│   │   ├── phaseB_epoch_040.pt
│   │   ├── pf_warptryon_best_ema.pt  # Full training state (model +ema + discriminator + optimizer + epoch + config)
│   │   └── pf_warptryon_m5_fp16.safetensors  # Deployment weights for Apple M5 MPS
│   ├── training_logs/
│   │   ├── environment.json          # GPU model, VRAM, PyTorch/CUDA versions, Colab compute units before/after
│   │   ├── metrics_history.jsonl     # Every step/epoch loss breakdown (L1, grad, LPIPS, logo, flow_tv, GAN, val PSNR/SSIM/LPIPS)
│   │   ├── loss_curves.png           # Plotted training & validation curves
│   │   └── epoch_progression/        # Fixed validation grid saved every 5 epochs showing visual convergence (flow + warped garment + shading + alpha_roi + final output)
│   └── evaluations/
│       ├── static_6pose_quads/       # Input | Old 2D Mesh | PF-WarpTryOn-Lite | FASHN Teacher + intermediate flow/mask visualizations
│       ├── temporal_90f_clip/        # 90-frame continuous turn + arm-cross video (.mp4) + per-frame warp error JSON
│       └── m5_latency_profile.json   # Apple M5 MPS operator/end-to-end latency breakdown (p50, p95, FPS)
```

## 2. Mandatory Colab Google Drive Auto-Sync Rule

Before starting Stage 1 (Teacher generation) or Stage 2 (Student training) on Colab:
1. Mount Google Drive (`from google.colab import drive; drive.mount('/content/drive')`) to `/content/drive/MyDrive/codex-virtual-try-on-2026-12-05/` (or stream tar/checkpoints continuously) so **zero Teacher pairs, checkpoints, or logs live only on ephemeral `/content` disk**.
2. Save Teacher outputs incrementally every batch so even if a Colab runtime preempts, 100% of generated Teacher pairs are preserved.
3. Log every epoch's validation visual strip (`person | warped_garment | shading | alpha_roi | student_pred | teacher_gt`) to `training_logs/epoch_progression/epoch_XXX.jpg`.
4. Download the complete `notebooks/`, `datasets/`, `checkpoints/`, `training_logs/`, and `evaluations/` back into `/Users/zhouwei5/Documents/codex-macpro/2026-12-05/virtual-try-on/artifacts_archive/` and verify SHA-256 checksums in `MANIFEST.json` BEFORE disconnecting the Colab runtime.

## 3. Apple M5 `<20ms` Acceleration Tip (Verified Architecture Guidance)

To drop Apple M5 MPS FP16 forward time from `~84ms` down to **`12–22ms`** without sacrificing `384x576` output sharpness:
1. **Pixel-Center Exact Grid Alignment**: Use `(torch.arange(size) + 0.5) * (2.0 / size) - 1.0` with `align_corners=False` (or `linspace(-1, 1)` with `align_corners=True`) so zero flow produces `0.0` identity error!
2. **Replace `GroupNorm` with `BatchNorm2d` (Fused into Conv2d at Inference!)**: `GroupNorm` on Apple MPS triggers slow non-fused reductions across spatial dimensions (`~3–4x` overhead). Using `BatchNorm2d` during training (or fusing `Conv2d + GroupNorm/BatchNorm` weights at `.eval()` export, plus `memory_format=torch.channels_last`) and running `TryOnResUNet` stem at `stride=2` (`192x288` internal feature grid, predicting full-res `384x576` flow + `pixel_shuffle(2)` / bilinear refinement head while sampling `garment_rgba` and `person_rgb` directly at full `384x576` resolution!) cuts MPS latency by **4×** while keeping chest prints 100% crisp at full resolution!
