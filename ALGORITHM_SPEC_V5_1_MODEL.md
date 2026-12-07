# ALGORITHM SPEC V5.1 — V4.3.1 Live Cadence Fix + `2:3` Fast-Canvas `(576, 384)` Authentic `16:9 -> 2:3` Webcam Distillation

## 0. Forensic Resolution of V5.0 Preflight Blocks & V4.3 `6.8 FPS` Window

1. **Why V5.0 `(432, 768)` + Garment Token Pruning Blocked at Both Preflight Gates**:
   - **Landscape RoPE Extrapolation (`stage1-smoke-overview.jpg`)**: Upstream `FASHN VTON v1.5` (`pipeline.py:107, 272`, `tryon_mmdit.py:213`) was pretrained **100% exclusively on `2:3` portrait `(864, 576)` (`72 x 48` patches: `row in [0..71], col in [0..47]`)** with identical `person` and `garment` grids (`x_pe == g_pe`). Running the frozen 20-step Base Teacher on `(432, 768)` (`row in [0..35], col in [0..63]`) fed unseen horizontal RoPE columns `48..63` and shifted `person` center (`col 32`) 16 patches away from `garment` `(576, 384)` center (`col 16`), destabilizing background preservation (`outer_background`) and pushing chest logos downward.
   - **Pretrained Softmax Attention Sinks (`garment_pruning.json` `20.04–26.33 dB`)**: Across 24 joint-attention MMDiT layers (`8 Double + 16 Single`), pure-white garment background tokens act as pretrained softmax attention sinks; dropping them shifts every query's softmax denominator.
   - **Data Hygiene Catches (`stage1-smoke-overview.jpg` & `native_input_samples.jpg`)**:
     - `oi-ea2ae6d58fcae323` (`desk` smoke row 2) is a **bronze Buddhist statue** whose title lacked English `"statue"`/`"buddha"`, and `oi-d29129dca0db2b` is a monochrome/sepia archival print.
     - Pre-Teacher synthetic `add_bulk` drew flat cartoon U-shaped overlays (`oi-44a6ab9940d9da`, `oi-e7423327417750`, `oi-ddb3608772e80c`), which breaks maskless `segmentation_free=True` Teacher conditioning.
2. **Why V4.3 Live Chrome 720p Hit `28.76 FPS` Display / `24.80 FPS` Mean Try-On Yet Dipped to `6.8 FPS` at `t = 44.2s`**:
   - Server painted `1,364 / 1,366` (`99.85%`) sent frames with zero `method=3` drops and zero local-M5 fallback stalls. The `816 ms` gap came from `dist/neural-stream-v30.js` (`bufferedAmount > 600000` = `1.08` packets and `performance.now() - job.sent > 42` discarding waiting `prepared` frames whenever a single round-trip exceeded `42 ms`), compounded by a duplicate `SemanticParser` LiteRT engine instantiation in `KeyframeRenderer.make()`. Both fixes are now landed in `dist/neural-stream-v30.js`, `dist/app.js`, and `engine/realtime_v30.py`.

## Track 1 — Immediate V4.3.1 Live Cadence Verification on `:8768` & `:8769`

1. Keep V4.3 live on `:8768` & `:8769` connected to the CUDA-`DWpose` + `jpeg-92-444` Colab worker:
   - Reload `:8769` so `engine/realtime_v30.py` shares the single `app.state.native_parser` instance with `keyframe_renderer.semantic_parser` (verify zero second `"ALREADY_EXISTS: Engine type already exists"` LiteRT init on keyframe arrival).
   - Verify `:8768` serves the updated `dist/neural-stream-v30.js` (`MAX_BUFFERED_BYTES = 1500000`, `MAX_PREPARED_AGE_MS = 180`).
   - Run an isolated foreground `engine.bench_chrome` verification (`--standalone --standalone-version v43 --require-keyframes --active-tab`, zero competing local MPS jobs) and confirm `browser_display_fps >= 28 FPS` and steady-state `fashn_optical_flow_cadence.min_window_fps >= 24 FPS` (inspect any remaining dip if `< 24 FPS` and fix before proceeding).

## Track 2 — V5.1 `2:3` Fast-Canvas `(576, 384)` Model Upgrade (Zero Pruning, 60-Second Smoke Gate First!)

Keep `:8768` / `:8769` and its V4.3 Colab inference worker running **uninterrupted** while running V5.1 on a separate cloud GPU (`Colab L4/A100` preferred; fall back to separate `Colab T4` + `Kaggle dual-T4` shards):

1. **Architecture — Preserve `2:3` Aspect Grid & Full Garment Tokens (`FAST = (576, 384)`, `3,072` Total Tokens, Zero Pruning)**:
   - Student & runtime canvas: **`FAST = (576, 384)`** (`48 x 32 = 1,536` image tokens + `1,536` garment tokens = **`3,072` total tokens**: `-55.6%` tokens & `-80%` self-attention FLOPs vs `6,912` at `864x576`, already benchmarked at `2.96 s` for 4 steps on T4 -> **`~2.2 s` at 3 steps on T4**, `< 0.8 s` on L4/A100!).
   - **`prune_garment_bg = False`**: Keep all `1,536` garment tokens (`garment_shape = (576, 384)`) so `x_pe == g_pe` and pretrained white-background softmax attention sinks remain 100% intact.
   - **Optional 2D RoPE Position Interpolation (`rope_scale`) in `FashnV15`**:
     - Support `rope_scale: float = 1.0` (default) or `1.5` (`864 / 576`): when `rope_scale != 1.0` (or `interpolate_rope_to_native=True`), scale `img_ids[..., 1]` to `torch.linspace(0, 71, H // 12)` (`* 1.5`) and `img_ids[..., 2]` to `torch.linspace(0, 47, W // 12)` (`* 1.5`) for both `x_ids` and `g_ids` so `(576, 384)` patches map onto the pretrained `(864, 576)` physical RoPE field `(0..71, 0..47)`.

2. **Clean Authentic Real-Person `16:9 -> 2:3` Dataset (`artifacts_archive/v51/`, `>= 1,050` Train + `>= 60` Val, `0%` CG, `0%` Synthetic Stickers)**:
   - **Delete `add_bulk` completely** from input preparation. Never paste synthetic shapes onto `person.png`.
   - **Authentic `bulk` Selection (`>= 368` train + `>= 21` val)**: Select real photos where the person genuinely wears long sleeves / sweaters / hoodies / jackets or raises an arm (`SemanticParser` upper-clothes `parse[4]` covering elbow/forearm corridors or wide torso/high collar, raised elbow/wrist `points[13:17]`, or outerwear title keywords).
   - **Strict Visual Real-Human Photo Filter (No Sculptures, Statues, or Sepia/Monochrome Prints)**:
     - Explicitly exclude `oi-ea2ae6d58fcae323`, `oi-d29129dca0db2b`, and prior suspect IDs (`oi-e90b7ec972104f48`, `oi-d39e5c48ced84524` if non-human), and expand title regex (`statue|statuette|sculpture|figurine|mannequin|puppet|painting|waxwork|buddha|bodhisattva|temple|bronze|marble|bust|relief|monument|doll|toy|sketch|drawing|illustration|engraving|vintage|historical`).
     - Enforce pixel-level real-human checks on every candidate crop:
       1. Color photo check: reject monochrome/sepia/bronze images (`median HSV saturation < 0.07` or `RGB channel correlation > 0.992`).
       2. Real human skin check: `SemanticParser` visible skin (`face + body_skin >= 0.025` of active `16:9` region) with **`>= 55%` of parsed skin pixels inside natural human YCbCr skin chrominance (`77 <= Cb <= 127` and `133 <= Cr <= 173`)**.
   - **Exact Runtime-Matched `16:9 -> 2:3` Framing**:
     - Crop each real photo / Google Flow frame to a `16:9` webcam view (`432 x 768`, `40%` `desk` close-ups, `35%` authentic `bulk`, `25%` `flow` real-motion) and letterbox onto `2:3` via centered `fit_canvas(..., border=cv2.BORDER_REPLICATE)` — matching `FashnV15.condition_pixels()` at runtime 1-to-1!
     - Strictly isolate the 6 blind static poses, 96-frame held-out Flow test clip, 2 real `1280x720` close-ups (`normal_indoor_shirt`, `wide_outerwear`), and the user's local private WeChat video (never upload private webcam frames to GitHub).

3. **Mandatory 90-Second 3-Sample Teacher Smoke Gate (`stage1-v51-smoke`) BEFORE Full Stage 1**:
   - Select 3 verified real validation samples (`1 desk`, `1 authentic bulk`, `1 flow`) and evaluate 3 Teacher modes (`20` steps, `guidance = 1.5`):
     - **Mode A**: Direct `(576, 384)` 20-step Base Teacher with `rope_scale = 1.5` (`linspace(0, 71, 48) x linspace(0, 47, 32)`).
     - **Mode B**: Direct `(576, 384)` 20-step Base Teacher with `rope_scale = 1.0` (`0..47 x 0..31`).
     - **Mode C (High-Res Teacher + Variance-Preserving Coupled Noise)**: Native `(864, 576)` 20-step Base Teacher (`z_0_864 = pack_noise([seed], (864, 576))`) -> area-downsampled `teacher_576x384.png` (`x_1`), paired with variance-normalized area-projected noise `z_0_576 = area_downsample(z_0_864, (576, 384)) / sigma_area` (`z_0_576 ~ N(0, 1)` deterministically coupled to `z_0_864 -> x_1`!).
   - Require **`3 / 3` `teacher_clothing_qc` pass** (`semantic_background_psnr >= 24 dB` on active `16:9` window, crisp single twin-mountain print, clean sleeve erasure) on the winning mode and save `artifacts_archive/v51/evaluations/stage1-v51-smoke-overview.jpg` + `stage1-v51-smoke.json` before launching full Stage 1!

4. **Stage 1 Generation + Stage 2 Discrete `2-3` Step Unrolled Distillation (`2,000` Updates on `(576, 384)`)**:
   - Generate `>= 1,050` accepted train + `>= 60` accepted val pairs under `artifacts_archive/v51/` (archiving all rejected QC samples to `artifacts_archive/v51/rejected_qc/`).
   - Train Rank-32, Alpha-32 Fast-LoRA (`fashn_v15_fast_lora_v51.safetensors`) on `(576, 384)` for `2,000` updates (`lr = 8e-5 -> 5e-6`):
     - Schedule-aligned Reflow velocity MSE (`50%` `get_rf_schedule(3, mu=1.5)[:-1] ± 0.015`, `50%` `U(0.01, 0.99)`).
     - Unrolled `2`-step / `3`-step trajectory loss on `50%` of micro-batches (`L1 + 0.35*LPIPS + 3.0*weighted_L1(fabric + 3*logo) + 1.5*sobel_edge_L1(dilate(logo) + boundary(fabric)) + 2.0*weighted_L1(erase)`), evaluated strictly inside the active `16:9` unpadded region (`box` of `fit_canvas`) so replicate letterbox bars never dilute garment/print gradients!
     - `20%` of 2-step unrolled batches use `t_start = 0.28` pose-warped SDEdit warm refresh on adjacent Flow frames.

5. **Acceptance Gates, Provenance & Live Hot-Swap**:
   - Held-out Val (`>= 60` pairs, `3` CFG-free steps on active `16:9` region): `PSNR >= 28.5 dB`, `SSIM >= 0.945`, `LPIPS <= 0.055`.
   - Colab T4 3-step keyframe round-trip **`<= 2.5 s`**; Chrome `1280x720` steady-state **`min_5s_window_fps >= 24 FPS`**; `face_alpha == 0` across all 6 blind static poses + `normal_indoor_shirt` + `wide_outerwear`; crisp single twin-mountain print without bottom clipping + clean sweater collar/sleeve erasure.
   - Archive 100% of `artifacts_archive/v51/` to private GitHub LFS `Userwei0418/virtual-try-on-training` with SHA-256 readback verification, then hot-swap Colab worker + `:8769` + `:8768` to V5.1.

