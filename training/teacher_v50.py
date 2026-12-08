"""Generate and audit exact native-resolution FASHN Teacher trajectories."""
import argparse
from collections import Counter
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from training.archive import append_record, read_lines, sha256, write_json
from training.fashn_v15 import BASE_SHA256, GARMENT_SHAPE, NOISE_VERSION, WEBCAM_NATIVE, FashnV15, pack_noise
from training.prepare_webcam_v50 import eligible_sources
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import GARMENT, REVISION
from training.teacher_v30 import save_masks
from training.teacher_v31 import teacher_masks


MANIFEST = Path("datasets/teacher_manifest.jsonl")
PREFLIGHT = Path("evaluations/garment_pruning.json")
TEACHER_STEPS = 20
GUIDANCE = 1.5
MIN_PSNR = 34.


def open_person(archive, row):
    source = archive / row["pair"] / row["person_name"]
    if row["native_shape"] != list(WEBCAM_NATIVE) or sha256(source) != row["input_sha256"]:
        raise ValueError(f"Invalid pre-cropped input for {row['sample_id']}")
    with Image.open(source) as image:
        person = np.asarray(image.convert("RGB"))
    if person.shape != (*WEBCAM_NATIVE, 3):
        raise ValueError(f"Source is not on the native canvas: {source}")
    return person


@torch.inference_mode()
def trajectory(runtime, pixels, poses, seeds):
    noise = pack_noise(seeds, WEBCAM_NATIVE, runtime.device, runtime.dtype)
    pred = runtime.euler(noise, runtime.tensor(pixels), runtime.tensor(poses), TEACHER_STEPS, guidance=GUIDANCE)
    if not torch.isfinite(pred).all().item():
        raise FloatingPointError("Nonfinite native Teacher output")
    return pred


def conditioned(runtime, people):
    pixels, poses, padding = runtime.condition_pixels(people)
    if any(box != (0, 0, WEBCAM_NATIVE[1], WEBCAM_NATIVE[0]) for box in padding) or not np.array_equal(pixels, people):
        raise ValueError("Teacher input was transformed after native crop selection")
    return pixels, poses, padding


def pruning_preflight(runtime, archive, weights, garment, source, rows):
    unique = {}
    for row in rows:
        if row["split"] == "val":
            unique.setdefault(row["category_v50"], row)
    covers = list(unique.values())
    if len(covers) != 3:
        raise ValueError("Pruning preflight requires desk, outerwear, and Flow validation sources")
    reference = []
    for row in covers:
        pixels, pose, _ = conditioned(runtime, [open_person(archive, row)])
        truth = trajectory(runtime, pixels, pose, [row["seed"]]).float().clamp(-1., 1.).cpu()
        reference.append((row, pixels, pose, truth))
    report = {"checkpoint": BASE_SHA256, "native_shape": list(WEBCAM_NATIVE), "garment_shape": list(GARMENT_SHAPE),
              "baseline_tokens": runtime.garment_token_count, "minimum_psnr_db": MIN_PSNR,
              "garment_sha256": sha256(GARMENT), "precision": str(runtime.dtype), "variants": [], "passed": False}
    output = archive / PREFLIGHT
    output.parent.mkdir(parents=True, exist_ok=True)
    for halo in (3, 5):
        pruned = FashnV15(weights, garment, runtime.device, WEBCAM_NATIVE, source=source, core=runtime.core,
                          garment_shape=GARMENT_SHAPE, prune_garment_bg=True, garment_dilation=halo,
                          dtype=runtime.dtype, load_pose_detector=False)
        scores = []
        for row, pixels, pose, truth in reference:
            actual = trajectory(pruned, pixels, pose, [row["seed"]]).float().clamp(-1., 1.).cpu()
            mse = float((actual - truth).square().mean()) / 4.
            scores.append({"sample_id": row["sample_id"], "category": row["category_v50"],
                           "psnr_db": float(-10 * np.log10(max(1e-12, mse)))})
        selected = int(pruned.garment_tokens.shape[1])
        report["variants"].append({"dilation": halo, "active_tokens": selected, "samples": scores})
        if selected < runtime.garment_token_count and min(x["psnr_db"] for x in scores) >= MIN_PSNR:
            report.update(passed=True, selected_dilation=halo)
        write_json(output, report)
        print(f"Zero-LoRA halo={halo}, active={selected}, PSNR={[round(x['psnr_db'], 3) for x in scores]}", flush=True)
        if report["passed"]:
            return report
    return report


def save_pair(archive, row, person, pose, teacher, parser, points, precision):
    rendered = np.asarray(teacher)
    original_parse = parser(person)
    reject, metrics, masks = teacher_masks(person, rendered, points, original_parse, parser(rendered))
    target = archive / ("rejected_qc" if reject else "datasets/teacher_pairs") / row["sample_id"]
    target.mkdir(parents=True, exist_ok=True)
    copyfile(archive / row["pair"] / row["person_name"], target / "person.png")
    teacher.save(target / "teacher.png")
    Image.fromarray(pose[..., 0]).save(target / "fashn_pose.png")
    np.save(target / "pose33.npy", points)
    np.savez_compressed(target / "parse6.npz", probability=np.uint8(np.rint(original_parse * 255)))
    if masks is not None:
        save_masks(target, points, masks)
    if sha256(target / "person.png") != row["input_sha256"]:
        raise ValueError("Serialized person pixels have changed since Teacher input selection")
    record = {**row, "pair": target.relative_to(archive).as_posix(), "accepted": not reject,
              "qc_reasons": reject, "qc_metrics": metrics, "diffusion_steps": TEACHER_STEPS,
              "guidance": GUIDANCE, "noise_version": NOISE_VERSION, "teacher_base_sha256": BASE_SHA256,
              "teacher_revision": REVISION, "teacher_precision": str(precision), "teacher_garment_pruned": False,
              "garment_shape": list(GARMENT_SHAPE), "garment_sha256": sha256(GARMENT),
              "teacher_sha256": sha256(target / "teacher.png"), "pose_condition_sha256": sha256(target / "fashn_pose.png")}
    append_record(archive / MANIFEST, record)
    return record


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Unexpected FASHN base weights")
    rows = eligible_sources(args.archive)
    if not rows:
        raise ValueError("No staged native webcam inputs")
    with Image.open(GARMENT) as file:
        garment = file.convert("RGBA")
    runtime = FashnV15(args.weights, garment, args.device, WEBCAM_NATIVE, source=str(args.source), garment_shape=GARMENT_SHAPE)
    if args.preflight or not (args.archive / PREFLIGHT).is_file():
        report = pruning_preflight(runtime, args.archive, args.weights, garment, str(args.source), rows)
        if args.preflight:
            return 0 if report["passed"] else 2
    parser = SemanticParser()
    seen = read_lines(args.archive / MANIFEST)
    done = {item["sample_id"] for item in seen}
    counts = Counter((row["split"], row["category_v50"], row["accepted"]) for row in seen)
    pending = [row for row in rows[args.shard_index::args.shards] if row["sample_id"] not in done]
    if args.limit:
        pending = pending[:args.limit]
    for offset in range(0, len(pending), args.batch):
        start = perf_counter()
        items = pending[offset:offset + args.batch]
        people = [open_person(args.archive, row) for row in items]
        pixels, poses, padding = conditioned(runtime, people)
        value = trajectory(runtime, pixels, poses, [row["seed"] for row in items])
        teachers = runtime.images(value, padding, [WEBCAM_NATIVE] * len(people))
        for row, person, pose, teacher in zip(items, people, poses, teachers, strict=True):
            points = np.load(args.archive / row["pair"] / "pose33.npy", allow_pickle=False)
            item = save_pair(args.archive, row, person, pose, teacher, parser, points, runtime.dtype)
            counts[row["split"], row["category_v50"], item["accepted"]] += 1
        print(f"Stage 1 step {min(offset + args.batch, len(pending))}/{len(pending)} "
              f"{perf_counter() - start:.2f}s · {dict(counts)}", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v50"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--limit", type=int)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    args = p.parse_args()
    if args.batch < 1 or not 0 <= args.shard_index < args.shards:
        p.error("Invalid shard or batch configuration")
    if args.shards > 1 and not args.archive.is_dir():
        p.error("Each shard needs its own pre-populated archive")
    raise SystemExit(run(args))
