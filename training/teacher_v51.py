"""Compare the three V5.1 Teacher modes and seal runtime-matched Reflow pairs."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from training.archive import append_record, read_lines, sha256, write_json
from training.fashn_v15 import BASE_SHA256, FAST, NATIVE, NOISE_VERSION, FashnV15, fit_canvas, pack_noise
from training.prepare_webcam_v51 import MANIFEST, source_allowed
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import GARMENT
from training.teacher_v30 import save_masks
from training.teacher_v31 import teacher_masks


MODES = {"A": (FAST, 1.5), "B": (FAST, 1.), "C": (NATIVE, 1.)}
SMOKE = Path("evaluations/stage1-v51-smoke.json")
PAIR_MANIFEST = Path("datasets/teacher_manifest.jsonl")
MODE_C_NOISE = "native_float32_area_3to2_variance_normalized_v1"


def project_noise(native):
    if tuple(native.shape[-2:]) != NATIVE:
        raise ValueError("Variance normalization is defined for the 864x576 native noise grid")

    def down_axis(array):
        blocks = array.unflatten(-1, (-1, 3))
        a, overlap, b = blocks.unbind(-1)
        return torch.stack((2 * a + overlap, overlap + 2 * b), dim=-1).flatten(-2) / 5**.5

    # Area weights are (2/3, 1/3), with variance 5/9 on each axis.
    # Neighboring positions share a source pixel, so only marginal variance is one.
    return down_axis(down_axis(native).transpose(-1, -2)).transpose(-1, -2).contiguous()


def record_input(archive, row):
    folder = archive / row["pair"]
    active = folder / "active_rgb.png"
    if not source_allowed(row) or sha256(active) != row["active_sha256"]:
        raise ValueError(f"Unapproved or modified V5.1 input: {row['sample_id']}")
    with Image.open(active) as image:
        return np.asarray(image.convert("RGB")), np.load(folder / "pose_active.npy", allow_pickle=False)


def runtime_for(args, mode, garment, previous):
    shape, scale = MODES[mode]
    runtime = FashnV15(args.weights, garment, args.device, shape, source=str(args.source),
                     core=None if previous is None else previous.core,
                     detector=None if previous is None else previous.detector,
                     garment_shape=shape, rope_scale=scale, prune_garment_bg=False)
    if not torch.equal(runtime.x_position, runtime.g_position) or runtime.active_garment_indices is not None:
        raise RuntimeError("V5.1 requires identical positional grids and no token pruning")
    return runtime


@torch.inference_mode()
def render(runtime, mode, people, seeds):
    pixels, hints, boxes = runtime.condition_pixels(people)
    noise = pack_noise(seeds, runtime.shape, runtime.device, runtime.dtype)
    values = runtime.euler(noise, runtime.tensor(pixels), runtime.tensor(hints), 20, guidance=1.5)
    if not torch.isfinite(values).all():
        raise RuntimeError("Non-finite V5.1 Teacher output")
    images = values.float().clamp(-1., 1.).add(1.).mul(127.5).permute(0, 2, 3, 1).cpu().numpy()
    if mode == "C":
        images = [cv2.resize(out, (FAST[1], FAST[0]), interpolation=cv2.INTER_AREA) for out in images]
        hints = [cv2.resize(hint[..., 0], (FAST[1], FAST[0]), interpolation=cv2.INTER_AREA)[..., None] for hint in hints]
        boxes = [fit_canvas(person, FAST, border=cv2.BORDER_REPLICATE)[1] for person in people]
    return [(np.rint(out).astype(np.uint8), hint[..., 0], box) for out, hint, box in zip(images, hints, boxes, strict=True)]


def quality_check(source, output, box, points, parser):
    x, y, w, h = box
    active = output[y:y + h, x:x + w]
    if source.shape[:2] != active.shape[:2]:
        source = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
    original = parser(source)
    target = parser(active)
    rejected, metrics, masks = teacher_masks(source, active, points, original, target)
    score = metrics.get("semantic_background_psnr")
    if score is None or score < 24:
        rejected.append("active_background_below_24db")
    if not metrics.get("logo_pixels"):
        rejected.append("missing_twin_mountain_print")
    return active, {"passed": not rejected, "qc_reasons": list(dict.fromkeys(rejected)), "qc": metrics}, masks


def smoke(args, rows, garment, parser):
    selected = set(args.smoke_ids)
    rows = [r for r in rows if r["sample_id"] in selected and r["split"] == "val"]
    order = ("desk", "bulk", "flow")
    if len(rows) != 3 or {r["category_v51"] for r in rows} != set(order):
        raise ValueError("Smoke gate requires one explicitly selected validation source in each category")
    rows.sort(key=lambda r: order.index(r["category_v51"]))
    inputs = [record_input(args.archive, row) for row in rows]
    people, points = zip(*inputs)
    destination = args.archive / "evaluations"
    destination.mkdir(parents=True, exist_ok=True)
    tiles, title = (350, 197), 30
    sheet = Image.new("RGB", (tiles[0] * 4, (tiles[1] + title) * 3), "#151922")
    labels = ImageDraw.Draw(sheet)
    for i, (row, image) in enumerate(zip(rows, people, strict=True)):
        y = i * (tiles[1] + title)
        labels.text((8, y + 7), f"Input | {row['category_v51']} | {row['sample_id']}", fill="white")
        sheet.paste(Image.fromarray(image).resize(tiles), (0, y + title))
    report = {"modes": {}, "automatic_winner": None, "visual_winner": None, "smoke_budget_s": 90,
              "noise_coupling_c": MODE_C_NOISE, "samples": [row["sample_id"] for row in rows]}
    runtime = None
    start = perf_counter()
    for column, mode in enumerate(MODES, 1):
        mode_start = perf_counter()
        runtime = runtime_for(args, mode, garment, runtime)
        results = []
        for offset in range(0, 3, args.batch):
            batch = rows[offset:offset + args.batch]
            results.extend(render(runtime, mode, people[offset:offset + len(batch)], [r["seed"] for r in batch]))
        stats = []
        for i, (row, source, pose, (image, _, box)) in enumerate(zip(rows, people, points, results, strict=True)):
            active, quality, _ = quality_check(source, image, box, pose, parser)
            stats.append({"sample_id": row["sample_id"], **quality})
            y = i * (tiles[1] + title)
            color = "#9ff0b0" if quality["passed"] else "#ffb3a2"
            score = quality["qc"].get("semantic_background_psnr")
            score_text = f"{score:.2f} dB" if score is not None else "no measured background"
            labels.text((column * tiles[0] + 8, y + 7), f"Mode {mode} | {score_text} | " +
                        ("QC PASS" if quality["passed"] else "QC FAIL"), fill=color)
            sheet.paste(Image.fromarray(active).resize(tiles), (column * tiles[0], y + title))
            Image.fromarray(image).save(destination / f"smoke-{mode}-{row['category_v51']}.png")
        passed = sum(r["passed"] for r in stats)
        report["modes"][mode] = {"samples": stats, "qc_passes": passed, "elapsed_s": perf_counter() - mode_start}
        report["elapsed_s"] = perf_counter() - start
        sheet.save(destination / "stage1-v51-smoke-overview.jpg", quality=91)
        write_json(args.archive / SMOKE, report)
        print(f"V5.1 smoke {mode}: {passed}/3 in {report['modes'][mode]['elapsed_s']:.1f}s", flush=True)
    candidates = [m for m, score in report["modes"].items() if score["qc_passes"] == 3]
    if candidates:
        report["automatic_winner"] = max(candidates, key=lambda m: min(
            r["qc"]["semantic_background_psnr"] for r in report["modes"][m]["samples"]))
    report["within_90_seconds"] = report["elapsed_s"] <= 90
    write_json(args.archive / SMOKE, report)


def label(args, rows, garment, parser):
    import json

    receipt = json.loads((args.archive / SMOKE).read_text())
    mode = receipt.get("visual_winner")
    if mode not in MODES or receipt["modes"][mode]["qc_passes"] != 3:
        raise ValueError("Full Stage 1 requires the completed 3/3 smoke and visual gate")
    runtime = runtime_for(args, mode, garment, None)
    previous = {r["sample_id"] for r in read_lines(args.archive / PAIR_MANIFEST)}
    pending = [r for r in rows[args.shard_index::args.shards] if r["sample_id"] not in previous]
    for offset in range(0, len(pending), args.batch):
        batch = pending[offset:offset + args.batch]
        inputs = [record_input(args.archive, row) for row in batch]
        images = render(runtime, mode, [r[0] for r in inputs], [r["seed"] for r in batch])
        for row, (source, pose), (image, hint, box) in zip(batch, inputs, images, strict=True):
            _, quality, masks = quality_check(source, image, box, pose, parser)
            folder = args.archive / ("datasets/teacher_pairs" if quality["passed"] else "rejected_qc") / row["sample_id"]
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(fit_canvas(source, FAST)[0]).save(folder / "person.png")
            Image.fromarray(image).save(folder / "teacher.png")
            Image.fromarray(hint).save(folder / "fashn_pose.png")
            np.save(folder / "pose_active.npy", pose)
            if masks is not None:
                save_masks(folder, pose, masks)
            append_record(args.archive / PAIR_MANIFEST, {**row, **quality, "accepted": quality["passed"],
                "pair": folder.relative_to(args.archive).as_posix(), "teacher_mode": mode, "active_box": box,
                "person_sha256": sha256(folder / "person.png"), "teacher_sha256": sha256(folder / "teacher.png"),
                "pose_sha256": sha256(folder / "fashn_pose.png"), "teacher_steps": 20, "guidance": 1.5,
                "base_sha256": BASE_SHA256, "noise_version": MODE_C_NOISE if mode == "C" else NOISE_VERSION})
        print(f"V5.1 Stage 1 step {min(offset + args.batch, len(pending))}/{len(pending)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v51"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--smoke-ids", nargs=3)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    args = p.parse_args()
    if args.batch < 1 or not 0 <= args.shard_index < args.shards:
        p.error("Invalid shard or batch")
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        p.error("Unexpected FASHN base checkpoint")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = read_lines(args.archive / MANIFEST)
    with Image.open(GARMENT) as base:
        garment = base.convert("RGBA")
    (smoke if args.smoke_ids else label)(args, rows, garment, SemanticParser())
