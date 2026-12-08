"""Generate and archive V5.3.1 native Teacher candidates after entry clearance."""

import argparse
from collections import Counter
import json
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
from training.hardware import v531_cuda_profile
from training.prepare_webcam_v53 import MANIFEST_V53, require_entry_gate
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import GARMENT, REVISION
from training.teacher_v30 import decomposed_targets


TEACHER_MANIFEST = Path("datasets/v531_teacher_manifest.jsonl")
TEACHER_STEPS, GUIDANCE = 20, 1.5
REQUIRED = {"train": 1050, "val": 60}


def shard_paths(archive, count, index):
    suffix = f"-shard-{index:02d}-of-{count:02d}" if count > 1 else ""
    return (archive / TEACHER_MANIFEST.with_stem(TEACHER_MANIFEST.stem + suffix),
            archive / f"training_logs/v531_teacher_summary{suffix}.json")


def merge_teacher_shards(archive, count):
    require_entry_gate(archive)
    ledgers, summaries = zip(*(shard_paths(archive, count, i) for i in range(count)), strict=True)
    workers = [json.loads(path.read_text()) for path in summaries]
    rows = [record for path in ledgers for record in read_lines(path)]
    expected = {row["sample_id"] for row in read_lines(archive / MANIFEST_V53)}
    if len(rows) != len(expected) or {row["sample_id"] for row in rows} != expected:
        raise ValueError("V5.3.1 Teacher shards do not cover each curated input exactly once")
    manifest = archive / TEACHER_MANIFEST
    staged = manifest.with_suffix(".tmp")
    staged.unlink(missing_ok=True)
    for row in sorted(rows, key=lambda record: record["sample_id"]):
        append_record(staged, row)
    staged.replace(manifest)
    accepted = Counter(row["split"] for row in rows if row["accepted"])
    passed = all(accepted[split] >= goal for split, goal in REQUIRED.items())
    write_json(archive / "training_logs/v531_teacher_summary.json", {"accepted": accepted, "inputs": len(rows),
               "passed": passed, "workers": workers, "gpu": [worker["gpu"] for worker in workers],
               "dtype": [worker["dtype"] for worker in workers]})
    if not passed:
        raise ValueError(f"Teacher QC quota not met: {dict(accepted)}")


def save_image(path, pixels):
    Image.fromarray(pixels).save(path)
    return sha256(path)


def archive_pair(archive, row, case, image, parser, *, compose_pair=compose, run_tag="v531", print_mask=None):
    output, alpha, erased, metrics = compose_pair(case, image, parser)
    reasons = quality_failures(metrics, background_floor=35, retained_ceiling=.03)
    reasons.extend(metrics.get("additional_rejections", ()))
    folder = archive / (f"datasets/{run_tag}_teacher_pairs" if not reasons else f"rejected_qc/{run_tag}") / row["sample_id"]
    folder.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = case["roi"]
    region = np.s_[y0:y1, x0:x1]
    active = output[region]
    original = case["rgb"][region]
    pad_mode = case.get("pad_mode", "zero")
    border = cv2.BORDER_REPLICATE if pad_mode == "white_replicate" else cv2.BORDER_CONSTANT
    target, _ = fit_canvas(active, NATIVE, border=border)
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
        if print_mask is None:
            anatomical, _ = decomposed_targets(original, active, case["roi_landmarks"])
            print_pixels = (anatomical["logo"] > .5) & cloth
        else:
            print_pixels = print_mask(active, cloth)
        for name, payload in (("fabric", cloth), ("logo", print_pixels), ("erase", erase)):
            mask, _ = fit_canvas(payload.astype(np.uint8) * 255, NATIVE, border=cv2.BORDER_CONSTANT,
                                 interpolation=cv2.INTER_NEAREST_EXACT)
            hashes[f"{name}.png"] = save_image(folder / f"{name}.png", mask)
    return {**row, "source_pair": row["pair"], "pair": folder.relative_to(archive).as_posix(),
            "accepted": not reasons, "rejected": reasons, "quality": metrics, "files": hashes,
            "roi": case["roi"], "active_box": case["active_box"], "shape": NATIVE, "pad_mode": pad_mode,
            "mode": "v53", "steps": TEACHER_STEPS, "guidance": GUIDANCE, "noise_version": NOISE_VERSION,
            "base_sha256": BASE_SHA256, "source_revision": REVISION}


@torch.inference_mode()
def label(args):
    archive = args.archive
    require_entry_gate(archive)
    hardware = v531_cuda_profile(args.device)
    batch_size = args.batch or hardware["default_teacher_batch"]
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Full V5.3.1 labeling requires the pinned base weights")
    rows = read_lines(archive / MANIFEST_V53)
    totals = Counter(r["split"] for r in rows)
    if totals["train"] < 1250 or totals["val"] < 90:
        raise ValueError(f"Insufficient authorized V5.3.1 inputs: {totals}")
    selected = rows[args.shard_index::args.shards]
    manifest, summary = shard_paths(archive, args.shards, args.shard_index)
    history = read_lines(manifest)
    prior = {r["sample_id"] for r in history}
    if len(prior) != len(history) or not prior <= {r["sample_id"] for r in selected}:
        raise ValueError("Duplicate or mismatched V5.3.1 label receipt")
    pending = [r for r in selected if r["sample_id"] not in prior]
    accepted = Counter(r["split"] for r in history if r["accepted"])
    parser = SemanticParser()
    with Image.open(GARMENT) as garment:
        runtime = FashnV15(args.weights, garment.convert("RGBA"), args.device, source=str(args.source), pad_mode="zero")
    providers = [getattr(runtime.detector.pose_estimation, name).get_providers() for name in ("session_det", "session_pose")]
    if not all(names and names[0] == "CUDAExecutionProvider" for names in providers):
        raise RuntimeError(f"Both DWpose sessions must prioritize CUDA: {providers}")
    print(f"V5.3.1 Teacher {hardware} batch={batch_size} shard={args.shard_index + 1}/{args.shards}", flush=True)
    for offset in range(0, len(pending), batch_size):
        start = perf_counter()
        batch = pending[offset:offset + batch_size]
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
            append_record(manifest, {**entry, "teacher_gpu": hardware["gpu"], "teacher_dtype": hardware["dtype"]})
            if entry["accepted"]:
                accepted[row["split"]] += 1
        print(f"V5.3.1 labels {len(prior) + offset + len(batch)}/{len(selected)} accepted={dict(accepted)} "
              f"elapsed={perf_counter() - start:.1f}s", flush=True)
    passed = all(accepted[split] >= limit for split, limit in REQUIRED.items()) if args.shards == 1 else None
    write_json(summary, {"accepted": accepted, "inputs": len(selected), "completed": True,
               "passed": passed, "dwpose_providers": providers, **hardware, "teacher_batch": batch_size})
    if passed is False:
        raise ValueError(f"Teacher QC quota not met: {dict(accepted)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "weights", "source"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, help="Defaults to the verified GPU profile")
    parser.add_argument("--shards", default=1, type=int)
    parser.add_argument("--shard-index", default=0, type=int)
    args = parser.parse_args()
    if (args.batch is not None and args.batch < 1) or not 0 <= args.shard_index < args.shards:
        parser.error("Use a positive batch and a valid shard index")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    label(args)
