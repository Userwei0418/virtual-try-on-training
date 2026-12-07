"""Run the five-image V5.2 clothing-agnostic gate on a separate CUDA worker."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from engine.livemirror_engine import edit_matte, semantic_pose, sized_maps, visible_roi
from training.agnostic_v52 import apache2_clothing_agnostic, body_landmarks
from training.archive import sha256, write_json
from training.distill_fashn_lora import load_lora
from training.fashn_v15 import BASE_SHA256, FashnV15, NATIVE, pack_noise
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import GARMENT, PoseReader, REVISION
from training.teacher_v30 import psnr, restore_pose


IDS = ("oi-38dde2b71edf6611", "oi-03feb3e6845bc3aa", "v12_vid_07_dramatic_sidelight_folds_f005",
       "normal_indoor_shirt", "wide_outerwear")
LORA_SHA = "84c890a8b679a73ea87dd33d5563cca50b7e6b0e240716556ec94e8f10874816"


def crop_points(points, box, width, height):
    x0, y0, x1, y1 = box
    local = points.copy()
    local[:, :2] = (local[:, :2] * (width, height) - (x0, y0)) / (x1 - x0, y1 - y0)
    return local


def prepare(rgb, parser, pose_reader, runtime, source, *, select_roi=visible_roi,
            make_agnostic=apache2_clothing_agnostic):
    height, width = rgb.shape[:2]
    old_parse = parser(rgb)
    points = restore_pose(rgb, pose_reader)
    if points is None or points[11:13, 3].min() < .35:
        estimated = semantic_pose(old_parse)
        if estimated is not None:
            points = estimated if points is None else points.copy()
            points[11:13] = estimated[11:13]
    box = select_roi(old_parse, points, width, height)
    x0, y0, x1, y1 = box
    region = rgb[y0:y1, x0:x1]
    keypoints = runtime.detector(region[..., ::-1].copy())
    landmarks = None if points is None else crop_points(points, box, width, height)
    landmarks = body_landmarks(keypoints, landmarks)
    old_maps = sized_maps(old_parse, (width, height))
    region_parse = old_maps[y0:y1, x0:x1].transpose(2, 0, 1)
    agnostic, mask, identity, exclusion = make_agnostic(
        region, region_parse, keypoints, landmarks, source=source)
    pixels, hint, active_box = runtime.zero_padded_condition(agnostic, keypoints)
    preview = rgb.copy()
    preview[y0:y1, x0:x1] = agnostic
    cv2.rectangle(preview, (x0, y0), (x1 - 1, y1 - 1), (115, 190, 240), 2)
    return {"rgb": rgb, "old_parse": old_parse, "old_maps": old_maps, "roi": box, "pixels": pixels,
            "hint": hint, "active_box": active_box, "mask": mask, "identity": identity, "preview": preview,
            "exclusion": exclusion, "dwpose": keypoints, "roi_landmarks": landmarks}


def compose(case, generated, parser):
    original, old_maps = case["rgb"], case["old_maps"]
    x0, y0, x1, y1 = case["roi"]
    roi = np.s_[y0:y1, x0:x1]
    changed = original.copy()
    changed[roi] = np.asarray(generated)
    target_parse = parser(changed)
    target_maps = sized_maps(target_parse, (original.shape[1], original.shape[0]))
    matte = edit_matte(original, changed, case["old_parse"], target_parse)
    alpha = np.zeros_like(matte)
    alpha[roi] = np.where(case["exclusion"], 0, matte[roi])
    identity = (old_maps[..., 1] >= .38) | (old_maps[..., 3] >= .38)
    identity = cv2.dilate(identity.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    identity[roi] |= case["identity"]
    alpha[identity] = 0
    output = np.rint(original + alpha[..., None] * (changed.astype(np.float32) - original)).astype(np.uint8)
    mask = np.zeros(original.shape[:2], dtype=bool)
    mask[roi] = case["mask"]
    scene = (old_maps[..., 0] >= .90) & ~mask
    # Compare neutral and saturated original garments alike. Count unchanged
    # original garment pixels that the rendered result still parses as clothes.
    old_cloth = (old_maps[..., 4] >= .50) & mask
    output_cloth = sized_maps(parser(output), (original.shape[1], original.shape[0]))[..., 4] >= .35
    delta = cv2.absdiff(original, output).max(-1)
    retained = old_cloth & output_cloth & (delta < 28)
    old_count = int(old_cloth.sum())
    report = {"background_psnr_db": psnr(original, output, scene), "raw_background_psnr_db": psnr(original, changed, scene),
              "scene_pixels": int(scene.sum()), "retained_original_clothes_ratio": float(retained.sum() / old_count) if old_count else None,
              "original_clothes_pixels": old_count, "face_alpha": float(alpha[identity].max(initial=0)),
              "gray_mask_fraction": float(mask.mean()), "matte_fraction": float((alpha > 0).mean())}
    report["numerical_pass"] = (report["background_psnr_db"] is not None and report["background_psnr_db"] >= 26
                               and report["retained_original_clothes_ratio"] is not None
                               and report["retained_original_clothes_ratio"] < .05 and report["face_alpha"] == 0)
    return output, alpha, mask, report


@torch.inference_mode()
def generate(runtime, cases, rows, archive, parser, *, mode, steps, guidance, batch):
    for offset in range(0, len(cases), batch):
        group, records = cases[offset:offset + batch], rows[offset:offset + batch]
        start = perf_counter()
        noise = pack_noise([r["seed"] for r in records], runtime.shape, runtime.device, runtime.dtype)
        pixels = runtime.tensor([case["pixels"] for case in group])
        hints = runtime.tensor([case["hint"] for case in group])
        value = runtime.euler(noise, pixels, hints, steps=steps, guidance=guidance)
        if not torch.isfinite(value).all().item():
            raise FloatingPointError(f"Non-finite {mode} output")
        out = runtime.images(value, [case["active_box"] for case in group],
                             [(case["roi"][3] - case["roi"][1], case["roi"][2] - case["roi"][0]) for case in group])
        batch_s = perf_counter() - start
        for case, image, row in zip(group, out, records, strict=True):
            output, alpha, mask, report = compose(case, image, parser)
            report.update(batch_inference_seconds=batch_s, inference_batch_size=len(group))
            row[mode] = report
            directory = archive / "evaluations" / "samples" / row["id"]
            directory.mkdir(parents=True, exist_ok=True)
            Image.fromarray(output).save(directory / f"{mode}.png")
            Image.fromarray(np.rint(alpha * 255).astype(np.uint8)).save(directory / f"{mode}-alpha.png")
            if mode == "teacher":
                Image.fromarray(mask.astype(np.uint8) * 255).save(directory / "final-mask.png")
            print(f"V5.2 {mode} {row['id']} {json.dumps(report)}", flush=True)


def make_sheet(archive, cases, rows, *, lora_steps=4, samples="samples", name="agnostic-ab-overview.jpg"):
    width, height, header = 350, 197, 30
    sheet = Image.new("RGB", (width * 4, (height + header) * len(rows)), "#121722")
    draw = ImageDraw.Draw(sheet)
    for index, (case, row) in enumerate(zip(cases, rows, strict=True)):
        y = index * (height + header)
        titles = [row["id"], "Visible ROI + 127-gray condition"]
        images = [Image.fromarray(case["rgb"]), Image.fromarray(case["preview"])]
        for mode, title in (("teacher", "20-step Base Teacher"), ("lora", f"{lora_steps}-step LoRA · Step 1250")):
            result = row[mode]
            score, retained = result["background_psnr_db"], result["retained_original_clothes_ratio"]
            subtitles = f"{score:.2f} dB" if score is not None else "scene unavailable"
            if retained is not None:
                subtitles += f" | {retained:.1%} old cloth"
            titles.append(f"{title} | {subtitles}")
            path = archive / "evaluations" / samples / row["id"] / f"{mode}.png"
            with Image.open(path) as image:
                images.append(image.copy())
        for col, (title, image) in enumerate(zip(titles, images, strict=True)):
            x = col * width
            draw.text((x + 6, y + 6), title, fill="white")
            letterboxed = ImageOps.pad(image, (width, height), method=Image.Resampling.LANCZOS, color="#121722")
            sheet.paste(letterboxed, (x, y + header))
    sheet.save(archive / "evaluations" / name, quality=92)


def run(args):
    if sha256(args.weights / "model.safetensors") != BASE_SHA256 or sha256(args.lora) != LORA_SHA:
        raise ValueError("Unexpected V5.2 base model or Step-1250 checkpoint")
    archive = args.archive
    rows = json.loads((archive / "datasets/ab_inputs.json").read_text())
    if tuple(row["id"] for row in rows) != IDS:
        raise ValueError("The V5.2 release gate requires the five pinned input cases in order")
    parser, pose_reader = SemanticParser(), PoseReader()
    with Image.open(GARMENT) as garment:
        runtime = FashnV15(args.weights, garment.convert("RGBA"), args.device, source=str(args.source), pad_mode="zero")
    cases = []
    started = perf_counter()
    for row in rows:
        path = archive / row["input"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Input SHA-256 mismatch: {row['id']}")
        with Image.open(path) as image:
            case = prepare(np.asarray(image.convert("RGB")), parser, pose_reader, runtime, args.source)
        cases.append(case)
        row.update(roi=case["roi"], active_box=case["active_box"])
        directory = archive / "evaluations" / "samples" / row["id"]
        directory.mkdir(parents=True, exist_ok=True)
        Image.fromarray(case["preview"]).save(directory / "condition-preview.png")
    generate(runtime, cases, rows, archive, parser, mode="teacher", steps=20, guidance=1.5, batch=args.batch)
    load_lora(runtime.core, args.lora, merge=True)
    generate(runtime, cases, rows, archive, parser, mode="lora", steps=4, guidance=1., batch=args.batch)
    make_sheet(archive, cases, rows)
    providers = getattr(runtime.detector.pose_estimation, "session_det", None)
    report = {"cases": rows, "duration_seconds": perf_counter() - started,
              "all_teacher_numerical_pass": all(row["teacher"]["numerical_pass"] for row in rows),
              "visual_pass": None, "source_revision": REVISION, "pad_mode": "zero", "fill_rgb": 127,
              "base_sha256": BASE_SHA256, "lora_sha256": LORA_SHA, "dtype": str(runtime.dtype),
              "gpu": torch.cuda.get_device_name(runtime.device), "dwpose_det_providers": providers.get_providers() if providers else None}
    write_json(archive / "evaluations" / "agnostic-ab-metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "weights", "source", "lora"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", default=2, type=int)
    args = parser.parse_args()
    if args.batch < 1 or not args.device.startswith("cuda"):
        parser.error("Phase 1 requires CUDA and a positive batch size")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args)
