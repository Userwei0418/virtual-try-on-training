"""Evaluate six pinned V5.3 cases on a CUDA worker reserved for Phase 1."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from engine.livemirror_engine import sized_maps
from training.agnostic_v53 import agnostic_edit_matte, apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import sha256, write_json
from training.distill_fashn_lora import load_lora
from training.evaluate_agnostic_v52 import IDS, LORA_SHA, make_sheet, prepare
from training.fashn_v15 import BASE_SHA256, FashnV15, NATIVE, pack_noise
from training.hardware import v531_cuda_profile
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import GARMENT, PoseReader, REVISION
from training.teacher_v30 import psnr


IDS_V53 = (IDS[0], "oi-9bbf8af223aa423f", *IDS[1:])
SAMPLES = "v531/samples"
GATE = Path("evaluations/v531-ab-metrics.json")


def white_collar_audit(original, result, old_clothes, identity):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    identity = identity.astype(np.uint8)
    band = (cv2.dilate(identity, kernel) > 0) & (cv2.erode(identity, kernel) == 0)
    white = (original.min(-1) >= 155) & (np.ptp(original, axis=-1) <= 45)
    collar = band & white & (old_clothes >= .22)
    remains = collar & (result.min(-1) >= 155) & (cv2.absdiff(original, result).max(-1) < 28)
    return {"original_white_collar_pixels": int(collar.sum()), "retained_white_collar_pixels": int(remains.sum()),
            "retained_fraction": float(remains.sum() / collar.sum()) if collar.any() else None}


def outer_shoulder_audit(old_clothes, target_clothes, alpha, case):
    x0, y0, x1, y1 = case["roi"]
    shoulders = case["roi_landmarks"][11:13]
    if min(shoulders[:, 3]) < .35:
        return {"candidate_pixels": 0, "undercovered_pixels": None}
    coords = shoulders[:, :2] * (x1 - x0, y1 - y0) + (x0, y0)
    span = np.linalg.norm(coords[0] - coords[1])
    if span <= 1:
        return {"candidate_pixels": 0, "undercovered_pixels": None}
    y, x = np.ogrid[:alpha.shape[0], :alpha.shape[1]]
    mid = coords.mean(axis=0)
    outer = ((np.abs(x - mid[0]) >= .34 * span) & (y >= mid[1] - .18 * span)
             & (y <= mid[1] + .30 * span))
    edge = outer & (old_clothes >= .22) & (target_clothes < .22)
    weak = edge & (alpha < .995)
    return {"candidate_pixels": int(edge.sum()), "undercovered_pixels": int(weak.sum()),
            "undercovered_fraction": float(weak.sum() / edge.sum()) if edge.any() else None}


def top_black_wedge_pixels(original, output, changed_clothes, erased):
    top = (erased[:24] & (changed_clothes[:24] < .25) & (original[:24].mean(axis=-1) >= 45)
           & (output[:24].max(axis=-1) <= 18))
    return int(top.sum())


def quality_failures(metrics, *, background_floor, retained_ceiling):
    failed = []
    if metrics["face_alpha"] != 0:
        failed.append("face_alpha")
    if metrics["top_black_wedge_pixels"] != 0:
        failed.append("top_black_wedge_pixels")
    scene = metrics["raw_background_psnr_db"]
    if scene is None or scene < background_floor:
        failed.append("raw_background_psnr_db")
    retained = metrics["retained_original_clothes_ratio"]
    if retained is None or retained >= retained_ceiling:
        failed.append("retained_original_clothes_ratio")
    return failed


def compose(case, image, parser):
    original = case["rgb"]
    x0, y0, x1, y1 = case["roi"]
    roi = np.s_[y0:y1, x0:x1]
    changed = original.copy()
    changed[roi] = np.asarray(image)
    width, height = original.shape[1], original.shape[0]
    target_parse = parser(changed)
    target_maps = sized_maps(target_parse, (width, height))
    mask = np.zeros((height, width), dtype=bool)
    mask[roi] = case["mask"]
    identity = np.zeros_like(mask)
    identity[roi] = case["identity"]
    exclusion = np.ones_like(mask)
    exclusion[roi] = case["exclusion"]
    alpha, matched = agnostic_edit_matte(original, changed, case["old_parse"], target_parse, mask, exclusion, return_rgb=True)
    output = np.rint(original + alpha[..., None] * (matched - original)).astype(np.uint8)
    old_maps = case["old_maps"]
    scene = (old_maps[..., 0] >= .90) & ~mask
    source_cloth = (old_maps[..., 4] >= .50) & mask
    output_cloth = sized_maps(parser(output), (width, height))[..., 4] >= .35
    retained = source_cloth & output_cloth & (cv2.absdiff(original, output).max(axis=-1) < 28)
    metrics = {
        "background_psnr_db": psnr(original, output, scene), "raw_background_psnr_db": psnr(original, changed, scene),
        "scene_pixels": int(scene.sum()), "face_alpha": float(alpha[identity].max(initial=0)),
        "face_keepout_pixels": int(identity.sum()), "erased_mask_fraction": float(mask.mean()),
        "top_black_wedge_pixels": top_black_wedge_pixels(original, output, target_maps[..., 4], mask),
        "retained_original_clothes_ratio": float(retained.sum() / source_cloth.sum()) if source_cloth.any() else None,
        "chin_white_rim": white_collar_audit(original, output, old_maps[..., 4], identity),
        "outer_shoulder_ghost": outer_shoulder_audit(old_maps[..., 4], target_maps[..., 4], alpha, case),
    }
    return output, alpha, mask, metrics


def infer(runtime, cases, rows, steps, guidance):
    noise = pack_noise([row["seed"] for row in rows], NATIVE, runtime.device, runtime.dtype)
    pixels = runtime.tensor([case["pixels"] for case in cases])
    hints = runtime.tensor([case["hint"] for case in cases])
    torch.cuda.synchronize(runtime.device)
    start = perf_counter()
    value = runtime.euler(noise, pixels, hints, steps, guidance)
    torch.cuda.synchronize(runtime.device)
    elapsed = (perf_counter() - start) * 1000
    if not torch.isfinite(value).all().item():
        raise FloatingPointError("Nonfinite V5.3 output")
    return value, elapsed


def render(runtime, cases, rows, parser, archive, mode, steps, guidance, batch):
    for offset in range(0, len(rows), batch):
        group, records = cases[offset:offset + batch], rows[offset:offset + batch]
        started = perf_counter()
        value, elapsed = infer(runtime, group, records, steps, guidance)
        sizes = [(c["roi"][3] - c["roi"][1], c["roi"][2] - c["roi"][0]) for c in group]
        images = runtime.images(value, [c["active_box"] for c in group], sizes)
        elapsed_with_decode_ms = (perf_counter() - started) * 1000
        for case, row, image in zip(group, records, images, strict=True):
            start = perf_counter()
            output, alpha, mask, metrics = compose(case, image, parser)
            metrics.update(batch_size=len(group), inference_ms=elapsed, decode_inclusive_ms=elapsed_with_decode_ms,
                           matte_ms=(perf_counter() - start) * 1000)
            row[mode] = metrics
            directory = archive / "evaluations" / SAMPLES / row["id"]
            Image.fromarray(output).save(directory / f"{mode}.png")
            Image.fromarray(np.rint(alpha * 255).astype(np.uint8)).save(directory / f"{mode}-alpha.png")
            if mode == "teacher":
                Image.fromarray(mask.astype(np.uint8) * 255).save(directory / "final-mask.png")
                image.save(directory / "teacher-raw-roi.png")
            print(f"V5.3.1 {mode} {row['id']} {json.dumps(metrics)}", flush=True)


@torch.inference_mode()
def run(args):
    hardware = v531_cuda_profile(args.device)
    if sha256(args.weights / "model.safetensors") != BASE_SHA256 or sha256(args.lora) != LORA_SHA:
        raise ValueError("Unexpected base checkpoint or Step-1250 adapter")
    root = args.archive
    rows = json.loads((root / "datasets/ab_inputs.json").read_text())
    if tuple(row["id"] for row in rows) != IDS_V53:
        raise ValueError("V5.3 requires the six pinned cases in order")
    parser, pose_reader = SemanticParser(), PoseReader()
    with Image.open(GARMENT) as garment:
        runtime = FashnV15(args.weights, garment.convert("RGBA"), args.device, source=str(args.source), pad_mode="zero")
    cases = []
    started = perf_counter()
    for row in rows:
        path = root / row["input"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Source pixels changed: {row['id']}")
        case_started = perf_counter()
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
            case = prepare(rgb, parser, pose_reader, runtime, args.source, select_roi=visible_roi_v53,
                           make_agnostic=apache2_clothing_agnostic_v53)
        x0, y0, x1, y1 = case["roi"]
        _, _, active_width, active_height = case["active_box"]
        row.update(roi=case["roi"], roi_fraction=(x1 - x0) * (y1 - y0) / np.prod(rgb.shape[:2]),
                   active_box=case["active_box"], padding_fraction=1 - active_width * active_height / np.prod(NATIVE),
                   preparation_ms=(perf_counter() - case_started) * 1000)
        cases.append(case)
        directory = root / "evaluations" / SAMPLES / row["id"]
        directory.mkdir(parents=True, exist_ok=True)
        Image.fromarray(case["preview"]).save(directory / "condition-preview.png")
    batch = args.batch or hardware["default_teacher_batch"]
    render(runtime, cases, rows, parser, root, "teacher", 20, 1.5, batch)
    load_lora(runtime.core, args.lora, merge=True)
    infer(runtime, cases[:1], rows[:1], 3, 1.)  # Exclude a complete warm-up from the six solo measurements.
    render(runtime, cases, rows, parser, root, "lora", 3, 1., 1)
    for row in rows:
        # The first fixture deliberately shows only the collarbone. It still
        # participates in the all-six black-edge assertion.
        row["pose_valid_for_gate"] = row["id"] != IDS_V53[0]
        row["teacher_gate_failures"] = quality_failures(row["teacher"], background_floor=38, retained_ceiling=.035)
    zero_wedges = all(row["teacher"]["top_black_wedge_pixels"] == 0 for row in rows)
    numerical = zero_wedges and all(not row["teacher_gate_failures"] for row in rows if row["pose_valid_for_gate"])
    make_sheet(root, cases, rows, lora_steps=3, samples=SAMPLES, name="v531-ab-overview.jpg")
    times = [row["lora"]["inference_ms"] for row in rows]
    report = {"cases": rows, "phase": 1, "revision": "v531", "all_six_zero_black_wedges": zero_wedges,
              "automatic_gate_passed": numerical, "visual_gate_passed": None, "phase2_approved": False,
              "duration_seconds": perf_counter() - started,
              "three_step_latency": {"batch_size": 1, "canvas_hw": NATIVE, "median_ms": float(np.median(times)),
                                     "min_ms": min(times), "max_ms": max(times), "includes_transport": False,
                                     "clock": "CUDA-synchronized wall time around Euler sampling, after one warm-up"},
              "base_sha256": BASE_SHA256, "lora_sha256": LORA_SHA, "source_revision": REVISION,
              "pad_mode": "zero", **hardware, "teacher_batch": batch,
              "dwpose_providers": [getattr(runtime.detector.pose_estimation, name).get_providers()
                                   for name in ("session_det", "session_pose")]}
    write_json(root / GATE, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "weights", "source", "lora"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, help="Defaults to the verified GPU profile")
    args = parser.parse_args()
    if (args.batch is not None and args.batch < 1) or not args.device.startswith("cuda"):
        parser.error("Phase 1 requires CUDA and a positive Teacher batch size")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args)
