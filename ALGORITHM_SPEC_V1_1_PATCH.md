# PF-WarpTryOn-Lite V1.1

This patch updates the source pool, Colab transport, accelerator profiles and Phase B optimization in [ALGORITHM_SPEC_V1.md](ALGORITHM_SPEC_V1.md). The directory layout and local retention requirements in [ARCHIVE_SPEC_V1.md](ARCHIVE_SPEC_V1.md) also apply. The private GitHub repository is the cloud mirror for V1.1.

## P0-1. Photo-first pool and camera perspective

- Assemble 600–1,000 distinct base frames before augmentation. Target roughly 420–540 photoreal base frames and at least 70% photoreal across the pool. Keep perspective CG at or below 30% of both the candidate pool and the QC-accepted train and validation subsets.
- Build 3- or 4-panel built-in ImageGen contact sheets of 25–35 fictional adults. Extract portrait frames at 576 × 864. Vary skin tone, gender presentation, adult build, red/white/yellow contrast polo, hoodie, crew neck, V-neck, stripes, warm/cool indoor side light, neutral through ±45° yaw, single and double arm crossing and opposite-shoulder touch. Supplement with CC0-1.0 or Apache-2.0 photographs carrying source and license evidence. Record original prompts, source hashes, crops, subject IDs, MediaPipe 33-point pose and QC results.
- Keep all views of each identity in one split. Reserve the six existing blind inputs and reference renders. Match their file hashes and IDs against the candidate pool and exclude them from TeacherPairs. Pose and paired illumination augmentation stay within the originating split.
- Render supplemental CG at 32 mm equivalent portrait perspective and rerun the held-out 90-frame left/center/right/arm-cross sequence. Retain old orthographic data with the `deprecated_ortho_cg` designation.

## P0-2. Colab archive and monitoring

- Use the Colab checkout's local archive, ordinarily `/content/virtual-try-on-training/artifacts_archive`. Git remotes are preconfigured for private repository `Userwei0418/virtual-try-on-training`. Use a run-scoped writable deployment key restricted to that repository. Store private credentials outside the repository and keep them out of notebook cells, archive logs and history.
- Publish each completed Teacher batch to the run branch with its QC metadata and Git LFS shard. Seal Phase A at epoch 15 and publish Phase B every 10 epochs. Retain the 20/40/60 checkpoints and best EMA. Archive the notebook, metrics, loss curves, validation strips, hardware details and final M5 export.
- Run via official Google Colab CLI and mirror stdout to a local file for Colab Monitor. Stage 1 prints `step i/N`. Stage 2 prints `epoch i/N`, loss, PSNR, SSIM, LPIPS and learning rate. Record compute units before and after the job from the account.
- Pull the run branch and LFS content to the Mac. Verify the complete SHA-256 manifest and restore and verify all Teacher shards and the source frames before releasing the training session.

## P0-3. Accelerator ladder

Request H100, A100 and L4 in that order. Inspect the actual assignment and accept any supported card with native CUDA BF16. Start Teacher batches of 12, 8 and 4 respectively, with automatic reduction on memory pressure. Cache the single flat-lay garment and its pose tensors outside the diffusion batch. L4 uses 20 sampling steps. H100/A100 retain the 20-versus-30-step pilot from V1 and may use the compiler with an eager fallback.

## P1. Student training

- Phase A runs 15 epochs of dense flow warmup with second-order smoothing. Phase B runs 60 epochs of joint distilled training with the V1 identity, alpha, gradient, perceptual and 3× logo losses. PatchGAN activates after Phase B epoch 15.
- Apply the same small affine transform to the person and pose. Calculate the transformed target from the eval-mode EMA under `torch.no_grad()`. Match the affinely warped live output against this target so consistency gradients flow through the original live output.
- Apply `CosineAnnealingLR` across Phase B. The generator starts at 2e-4 and ends at 1e-5, with the appearance-flow group at 0.2×. Save and restore the scheduler along with the optimizer and EMA.

## Local acceptance

Use the trained M5 FP16 export on the six blind inputs and the new perspective 90-frame motion clip. Produce four-way input, mesh, student and Teacher comparisons plus timing and quality JSON under `dist/benchmark/`. Verify the blind visuals, held-out PSNR ≥ 27.5 dB, SSIM ≥ 0.91 and LPIPS ≤ 0.065, the 33 ms model latency limit, 24 FPS Chrome camera throughput and temporal stability from V1.
