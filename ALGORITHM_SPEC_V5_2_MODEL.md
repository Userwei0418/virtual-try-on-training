# ALGORITHM SPEC V5.2 — Visual A/B Validation + Gated `(576, 384)` 3-Step Distillation Plan

Execute Phase 1 -> Phase 2 strictly in order (keeping live `:8768` / `:8769` V4.3.1 `29.94 FPS` / `25.2 FPS` min-5s service running uninterrupted!).

### Two Upstream `FASHN VTON v1.5` Findings Explaining Mode C 1/3 Smoke Result
1. **Upstream Uses Black `BORDER_CONSTANT (0, 0, 0)` Padding (`preprocessing/transforms.py:129`), NOT `BORDER_REPLICATE`**:
   - Official `TryOnPipeline` (`pipeline.py:272-275`) pads `ca_image`, `garment_image`, and `person_pose` via `PadToShape(fill_value=0)` (`cv2.BORDER_CONSTANT, value=(0, 0, 0)`).
   - Previously `fit_canvas` used `cv2.BORDER_REPLICATE`, which smeared bright edge lamps (`v12_vid_07_dramatic_sidelight_folds_f005`) into 270 px orange smear curtains (shifting active background exposure to `16.49 dB`) and smeared close-up shirts (`oi-38dde2b71edf6611`, `normal_indoor_shirt.jpg`) 270 px downward so FASHN placed the chest print straddling the bottom crop line.
   - Furthermore, live `KeyframeRenderer.make()` (`engine/livemirror_engine.py:454`) crops `visible_roi(parse, points, w, h)` (`~1:1` to `3:4` person ROI) before `fit_canvas`, avoiding `62.5%` letterbox bars.
2. **Upstream Erases Bulky Long Sleeves & Collars via `127`-Gray `create_clothing_agnostic_image` (`preprocessing/agnostic.py:150-228`)**:
   - When replacing bulky long sleeves (`oi-03feb3e6845bc3aa` white chef coat, `wide_outerwear.jpg`, or color-block sweaters on arm raise) with a short-sleeve T-shirt, `FASHN VTON v1.5` expects `ca_image` with old upper clothes + arm/torso corridors filled with **`127` gray `(127, 127, 127)`**.
   - Implement `apache2_clothing_agnostic(rgb, parse, dwpose_dict, points33)` using **100% `Apache-2.0` components** (MediaPipe `SemanticParser` `parse[0..5]` + `DWpose` `bodies`, `faces`, and `hands` `(2, 21, 2)` from `dwpose.py:123` + pinned `fashn_vton.preprocessing.masks` `dilate_mask`, `create_bounded_mask`, `create_contour_following_mask`, `asymmetric_dilate_mask`, and distance-transform hybrid bounded mask with `min_distance_threshold=100.0, baseline_height=864.0` — strictly zero `fashn_human_parser` SegFormer import!):
     - `base_mask`: `(parse[4] >= 0.35` clipped above `hip_y + 0.10*span` when hips are visible`)` UNION arm/torso capsules (`radius = round(0.16*span)` along `shoulder->elbow->wrist` + torso quad intersected with `(1 - parse[0]) >= 0.30`).
     - Inflate with exact upstream `s = H / 864.0` (`buffer 4*s`, `contour brush 18*s`, `hybrid 100*s`, `asymmetric left/right=33*s, up/down=16*s`).
     - `exclusion_mask`: (a) face & hair identity `dilate((parse[1]>=0.38)|(parse[3]>=0.38), 5x5)` union `DWpose` `faces` hull, plus bare upper-throat skin `(parse[2]>=0.55)&(parse[4]<0.20)` strictly above `shoulder_mid_y - 0.22*span` (preserving chin/throat while allowing thick sweater crew-neck collars `parse[4]>=0.20` to be erased); (b) `DWpose` `hands` (`>=3` visible points convex hull dilated by `max(4, round(0.055*span))` intersected with `(parse[2]>=0.30)|(parse[4]<0.35)`, fallback `points33[15:23]`); (c) lower body below `hip_y + 0.12*span`.
     - `final_mask = (buffer_mask | ca_mask) & ~exclusion_mask`; `ca_rgb = rgb.copy(); ca_rgb[final_mask] = 127`.

### Phase 1 — Fast 5-Image Visual A/B Validation (`artifacts_archive/v52/evaluations/agnostic-ab-overview.jpg` & `agnostic-ab-metrics.json`)
- Add `pad_mode="zero"` (`cv2.BORDER_CONSTANT, value=(0, 0, 0)` for `person`/`ca_image`, `garment` after white-alpha composite, and `pose`) in `FashnV15`.
- On a separate cloud GPU (`Colab` preferred; `Kaggle T4` fallback), evaluate 5 hard-case images (`oi-38dde2b71edf6611`, `oi-03feb3e6845bc3aa` white chef coat, `v12_vid_07_dramatic_sidelight_folds_f005`, `normal_indoor_shirt.jpg`, `wide_outerwear.jpg`) in a 5x4 sheet:
  - Col 1: Original Input
  - Col 2: `visible_roi` + `127`-gray `apache2_clothing_agnostic` preview
  - Col 3: 20-step Base Teacher (`864x576`, `pad_mode="zero"`, `127`-gray `ca_image`) pasted back & composited via `edit_matte`
  - Col 4: Existing 4-step Step-1250 Fast-LoRA (`864x576`, `pad_mode="zero"`, `127`-gray `ca_image`) pasted back & composited via `edit_matte`

### Phase 2 — Gated Continuation into `(576, 384)` 3-Step Distillation
- Verify on Col 3: unmasked scene background `PSNR >= 26.0 dB` (`semantic_scene & ~final_mask_fullframe`), `retained_original_clothes_ratio < 0.05` (confirming white chef coat & `wide_outerwear` bulky sleeves are cleanly erased!), `face_alpha == 0`, and unclipped twin-mountain chest print on `normal_indoor_shirt.jpg`.
- If Phase 1 passes visually & numerically, immediately run V5.2 Stage 1 (`>= 1,050` train + `>= 60` val authentic pairs with `desk` `max_shoulder_y <= 0.46`, `visible_roi` + `pad_mode="zero"` + `apache2_clothing_agnostic` `864x576` 20-step Teacher -> `(576, 384)` `MODE_C_NOISE` coupled pairs) + Stage 2 (`2,000`-step `(576, 384)` Rank-32 discrete `2-3` step unrolled distillation feeding the same `pad_mode="zero"` + `127`-gray `ca_image`), archive 100% to private GitHub LFS `artifacts_archive/v52/` (`SHA-256` verified; never upload private WeChat video/frames), pass all blind/closeup/latency (`<= 2.5s` T4)/FPS (`>= 24 FPS` min 5s) gates, and hot-swap `:8781` + `:8769` + `:8768`; otherwise stop after archiving Phase 1 so we inspect `agnostic-ab-overview.jpg`.
