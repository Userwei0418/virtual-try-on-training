# Virtual Try-On V4.1 — Immediate Production Cutover of `FASHN 1.5 Fast-LoRA + LiveMirror` (Retiring `V3.1` CNN Student)

## 0. Executive Directive ("可以 你来决定就行 我只看效果" — 2026-12-07T15:34+08:00)

Visual and quantitative inspection of all Milestone-1 outputs proves:
- **`FASHN 1.5 Fast-LoRA` (Step `1250`, `87.8 MB`) + `LiveMirror` Optical-Flow Engine** already achieves **`PSNR 28.64 dB / SSIM 0.9469 / LPIPS 0.0583`** across the 55 held-out real pairs, `0` face alpha across all 8 blind/close-up cases, `0` rectangular crop boxes on `1280x720`, and **`29.81 FPS` display / `29.48 FPS` optical-flow updates (`7.8 ms` flow)** in Chrome 720p.
- Conversely, **`PFWarpTryOnV31` (small CNN student)** remains stuck at `PSNR 20.02 dB / Logo IoU 0.0002` with blurry chest smudges after 22 epochs, and keeping it coupled via `mirror.prime()` + `verify_release_v40.py` both degrades Frame-0 visual quality and blocks `:8768` / `:8769` production cutover.

### Mandatory Immediate Actions (Execute Now Without Delay)

1. **STOP All `PFWarpTryOnV31` Student Training Jobs Immediately**:
   - Cancel/stop any running or queued `PFWarpTryOnV31` student training on Colab and Kaggle right now so zero additional GPU time is spent on the small CNN student. Preserve existing `v30/v40` student logs/snapshots in `artifacts_archive/` for provenance only.

2. **Decouple `LiveMirror` 100% from `RealtimeEngineV30 / PFWarpTryOnV31` (`engine/realtime_v30.py` & `engine/livemirror_engine.py`)**:
   - Make **`fashn_livemirror` (`fashn-livemirror-v4`)** the standalone primary neural mode on `:8768` (`dist/index.html` `#render-mode` default `selected`) and `:8769` — **do NOT load or run `student_v30` / `student_v31` inside `fashn_livemirror` and NEVER call `mirror.prime()` with CNN student output!**
   - Before Keyframe 1 arrives (`mirror.current is None`), immediately trigger `mirror.submit(...)` and return an empty transparent patch (`PATCH_BOUNDS.pack(0, 0, 0, 0)`, `method = 3`) so the user sees crisp `1280x720` `30 FPS` mirror video for the initial moment; when Keyframe 1 arrives (`self.previous is None`), ramp its opacity smoothly from `0.0 -> 1.0` over `FADE_FRAMES = 5` frames (`fade_frames` starting at `0`), and cross-fade subsequent keyframes over `5` frames!

3. **Fix Close-Up Chin Top-Padding Geometry in `fit_canvas` (`training/fashn_v15.py` / `engine/livemirror_engine.py`)**:
   - Root cause of shrunken chest logo on wide `16:9` close-ups (`wide_outerwear` in `closeup_overview.jpg`): `fit_canvas` centered a `16:9` crop (`e.g. 576x324`) vertically inside `576x864`, creating `270 px` of vertical `BORDER_REPLICATE` chin-smear stripes above `y = 0`!
   - **Fix**: When the ROI touches or is near the top camera edge (`y0 <= 0.04 * frame_h`, i.e., chin/head cropped at top of webcam), **anchor the resized image near the top of the `2:3` canvas (`top = min(24, out_h - ch)`, `bottom = out_h - ch - top`)** instead of centering (`(out_h - ch) // 2`)! Extending the bottom border downward below the chest matches natural `2:3` portrait anatomy, eliminates smeared chin bars above the head, and restores full-scale twin-mountain chest print proportions on `16:9` close-ups! Verify this immediately on `normal_indoor_shirt` and `wide_outerwear`!

4. **Attach Fast Remote Colab GPU Keyframe Worker + Automatic Local M5 Fallback (`engine/livemirror_engine.py` & `engine/fashn_keyframe_worker.py`)**:
   - Update `KeyframeRenderer.sample()` so if `remote_url` is configured, it uses the fast remote GPU worker (`4–6` steps on `A100/L4/T4` $\to$ `~0.25s–1.4s` per native `576x864` keyframe, `0%` local M5 GPU contention $\to$ locked `29.8 FPS` in Chrome with `min_window_fps >= 26 FPS`!), AND if `remote_url` times out or disconnects, it **seamlessly falls back to local M5 `FashnV15` + `fashn_v15_fast_lora.safetensors`** without dropping the WebSocket stream!
   - Keep `1` active Colab GPU keyframe worker (`L4/A100` if available, else `T4 FP16`) tunneled to `:8769` right now so the user gets instant `~1s` keyframe refresh & zero-drop `30 FPS` live webcam performance when testing `http://127.0.0.1:8768/`!

5. **Update `engine/verify_release_v40.py` to V4.1 Standalone `fashn_livemirror` Gates & Cut Over `:8768` + `:8769` NOW**:
   - Remove all `v31` student gates from `verify_release_v40.py`; verify standalone `fashn_livemirror` (`Step 1250` `fashn_v15_fast_lora.safetensors` copied to `artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors`):
     - `PSNR >= 28.5 dB`, `SSIM >= 0.92`, `LPIPS <= 0.060` on the 55 held-out real pairs (`28.64 / 0.9469 / 0.0583`);
     - Re-render `blind_overview.jpg` + `closeup_overview.jpg` with the top-anchored `fit_canvas` fix (`0` face alpha, `0` crop box, improved `wide_outerwear` chest print);
     - Verify Chrome `1280x720` live `fashn_livemirror` (`display_fps >= 28`, `optical_flow_fps >= 24`, `min_5s_window_fps >= 24`);
   - **Hot-reload production `:8768` and `:8769` onto V4.1 `fashn_livemirror` immediately**, commit & push all V4.1 artifacts/manifests to GitHub LFS (`Userwei0418/virtual-try-on-training`), and report live readiness!
