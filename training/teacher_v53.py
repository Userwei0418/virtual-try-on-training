"""Generate and archive V5.3.1 native Teacher candidates after entry clearance."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from training.agnostic_v53 import apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import append_record, read_lines, sha256, write_json
from training.evaluate_agnostic_v52 import prepare
from training.evaluate_agnostic_v53 import compose, infer, quality_failures
from training.fashn_v15 import BASE_SHA256, FashnV15, NATIVE, NOISE_VERSION, fit_canvas
from training.prepare_webcam_v53 import MANIFEST_V53, require_entry_gate
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import GARMENT, REVISION
from training.teacher_v30 import decomposed_targets


TEACHER_MANIFEST = Path("datasets/v531_teacher_manifest.jsonl")
TEACHER_STEPS, GUIDANCE = 20, 1.5
REQUIRED = {"train": 1050, "val": 60}


def save_image(path, pixels):
    Image.fromarray(pixels).save(path)
    return sha256(path)


def archive_pair(archive, row, case, image, parser):
    output, alpha, erased, metrics = compose(case, image, parser)
    reasons = quality_failures(metrics, background_floor=35, retained_ceiling=.03)
    folder = archive / ("datasets/v531_teacher_pairs" if not reasons else "rejected_qc/v531") / row["sample_id"]
    folder.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = case["roi"]
    region = np.s_[y0:y1, x0:x1]
    active = output[region]
    original = case["rgb"][region]
    target, _ = fit_canvas(active, NATIVE, border=cv2.BORDER_CONSTANT)
    identity = np.rint(alpha * 255).astype(np.uint8)
    hashes = {
        "condition.png": save_image(folder / "condition.png", case["pixels"]),
        "target.png": save_image(folder / "target.png", target),
        "teacher.png": save_image(folder / "teacher.png", output),
        "teacher_raw_roi.png": save_image(folder / "teacher_raw_roi.png", np.asarray(image)),
        "alpha.png": save_image(folder / "alpha.png", identity),
        "final_mask.png": save_image(folder / "final_mask.png", erased.astype(np.uint8) * 255),
        "fashn_pose.png": save_image(folder / "fashn_pose.png", case["hint"][..., 0]),
    }
    np.save(folder / "pose33_roi.npy", case["roi_landmarks"])
    hashes["pose33_roi.npy"] = sha256(folder / "pose33_roi.npy")
    if not reasons:
        height, width = active.shape[:2]
        prediction = cv2.resize(parser(active).transpose(1, 2, 0), (width, height))
        protected = case["exclusion"]
        cloth = (prediction[..., 4] >= .40) & ~protected
        old_cloth = case["old_maps"][region][..., 4] >= .25
        erase = old_cloth & ~cloth & case["mask"]
        anatomical, _ = decomposed_targets(original, active, case["roi_landmarks"])
        for name, payload in (("fabric", cloth), ("logo", (anatomical["logo"] > .5) & cloth), ("erase", erase)):
            mask, _ = fit_canvas(payload.astype(np.uint8) * 255, NATIVE, border=cv2.BORDER_CONSTANT,
                                 interpolation=cv2.INTER_NEAREST_EXACT)
            hashes[f"{name}.png"] = save_image(folder / f"{name}.png", mask)
    return {**row, "source_pair": row["pair"], "pair": folder.relative_to(archive).as_posix(),
            "accepted": not reasons, "rejected": reasons, "quality": metrics, "files": hashes,
            "roi": case["roi"], "active_box": case["active_box"], "shape": NATIVE, "pad_mode": "zero",
            "mode": "v53", "steps": TEACHER_STEPS, "guidance": GUIDANCE, "noise_version": NOISE_VERSION,
            "base_sha256": BASE_SHA256, "source_revision": REVISION}


@torch.inference_mode()
def label(args):
    archive = args.archive
    require_entry_gate(archive)
    if torch.cuda.get_device_name(args.device) != "NVIDIA L4" or sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Full V5.3.1 labeling requires the approved independent L4 and pinned base weights")
    rows = read_lines(archive / MANIFEST_V53)
    totals = Counter(r["split"] for r in rows)
    if totals["train"] < 1250 or totals["val"] < 90:
        raise ValueError(f"Insufficient authorized V5.3.1 inputs: {totals}")
    history = read_lines(archive / TEACHER_MANIFEST)
    prior = {r["sample_id"] for r in history}
    if len(prior) != len(history):
        raise ValueError("Duplicate V5.3.1 label receipt")
    pending = [r for r in rows if r["sample_id"] not in prior]
    accepted = Counter(r["split"] for r in history if r["accepted"])
    parser = SemanticParser()
    with Image.open(GARMENT) as garment:
        runtime = FashnV15(args.weights, garment.convert("RGBA"), args.device, source=str(args.source), pad_mode="zero")
    providers = [getattr(runtime.detector.pose_estimation, name).get_providers() for name in ("session_det", "session_pose")]
    if not all(names and names[0] == "CUDAExecutionProvider" for names in providers):
        raise RuntimeError(f"Both DWpose sessions must prioritize CUDA: {providers}")
    for offset in range(0, len(pending), args.batch):
        start = perf_counter()
        batch = pending[offset:offset + args.batch]
        cases = []
        for row in batch:
            folder = archive / row["pair"]
            path = folder / "person.png"
            if sha256(path) != row["input_sha256"]:
                raise ValueError(f"Input SHA-256 changed for {row['sample_id']}")
            with Image.open(path) as image:
                original = np.asarray(image.convert("RGB"))
            points = np.load(folder / "pose33.npy", allow_pickle=False)
            cases.append(prepare(original, parser, lambda _: points, runtime, args.source, select_roi=visible_roi_v53,
                                 make_agnostic=apache2_clothing_agnostic_v53))
        images, _ = infer(runtime, cases, batch, TEACHER_STEPS, GUIDANCE)
        outputs = runtime.images(images, [case["active_box"] for case in cases],
                                 [(c["roi"][3] - c["roi"][1], c["roi"][2] - c["roi"][0]) for c in cases])
        for row, case, image in zip(batch, cases, outputs, strict=True):
            entry = archive_pair(archive, row, case, image, parser)
            append_record(archive / TEACHER_MANIFEST, entry)
            if entry["accepted"]:
                accepted[row["split"]] += 1
        print(f"V5.3.1 labels {len(prior) + offset + len(batch)}/{len(rows)} accepted={dict(accepted)} "
              f"elapsed={perf_counter() - start:.1f}s", flush=True)
    passed = all(accepted[split] >= limit for split, limit in REQUIRED.items())
    write_json(archive / "training_logs/v531_teacher_summary.json", {"accepted": accepted, "inputs": totals,
               "passed": passed, "dwpose_providers": providers})
    if not passed:
        raise ValueError(f"Teacher QC quota not met: {dict(accepted)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "weights", "source"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", default=3, type=int)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    label(args)
