"""Measure V6.0 quality on an unseen-person and unseen-garment matrix."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from engine.livemirror_engine import sized_maps
from training.agnostic_v53 import apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import SEED, append_record, read_lines, sha256, write_json
from training.distill_fashn_lora import load_lora
from training.evaluate_agnostic_v52 import prepare
from training.evaluate_agnostic_v53 import compose, infer
from training.fashn_v15 import FAST, NATIVE, FashnV15, pack_noise
from training.garments_v60 import active_catalog
from training.teacher_factory import GARMENT
from training.teacher_v60 import fidelity
from training.real_sources_v31 import SemanticParser


METRICS = ("lpips_to_teacher", "garment_lpips", "garment_delta_e", "retained_original_clothes_ratio", "silhouette_drift")


def image_tensor(rgb, device):
    arr = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].to(device, torch.float32) / 127.5 - 1


def person_selection(rows, n):
    dedicated = [row for row in rows if row.get("v60_role") == "final_holdout"]
    if dedicated:
        rows = dedicated
    rng = random.Random(SEED + 622)
    by_group = defaultdict(list)
    for row in rows:
        if row["split"] == "val":
            by_group[row["job_id"]].append(row)
    bins = defaultdict(list)
    for group in by_group.values():
        entry = rng.choice(group)
        bins[entry["category_v53"]].append(entry)
    for candidates in bins.values():
        rng.shuffle(candidates)
    result = []
    for index in range(max(map(len, bins.values()), default=0)):
        result.extend(group[index] for group in bins.values() if index < len(group))
    if len(result) < n:
        raise ValueError(f"Found only {len(result)} disjoint held-out person groups")
    return result[:n]


@torch.inference_mode()
def run(args):
    summary = json.loads((args.archive / "evaluations/v60-feasibility.json").read_text())
    shape = tuple(summary["release_serving_canvas_hw"])
    with Image.open(GARMENT) as original:
        garment = original.convert("RGBA")
    from safetensors import safe_open

    with safe_open(args.lora, framework="pt") as checkpoint:
        pad_mode = (checkpoint.metadata() or {}).get("pad_mode", "zero")
    config = {"source": str(args.source), "pad_mode": pad_mode}
    base = FashnV15(args.weights, garment, args.device, NATIVE, **config)
    student = FashnV15(args.weights, garment, args.device, shape, detector=base.detector,
                      rope_scale=1.5 if shape == FAST else 1., **config)
    adapter = load_lora(student.core, args.lora, merge=True)
    if (adapter.get("release"), adapter.get("steps"), adapter.get("guidance")) != ("v60", "3", "1.0"):
        raise ValueError("Expected the trained V6.0 three-step adapter")
    parser, perceptual = SemanticParser(), lpips.LPIPS(net="alex").to(student.device).eval()
    people = person_selection(read_lines(args.people / "datasets/v531_source_manifest.jsonl"), args.person_count)
    garments = active_catalog(args.garments) if pad_mode != "zero" else read_lines(args.garments / "manifest.jsonl")
    unseen = [row for row in garments if row["split"] == "heldout"][:args.unseen_count]
    seen_pool = {row["category"]: row for row in garments if row["split"] == "train"}
    roster = [("unseen", row) for row in unseen] + [("seen", row) for row in seen_pool.values()]
    if len(unseen) < args.unseen_count:
        raise ValueError("Insufficient held-out garment records")
    output = args.archive / "evaluations/holdout"
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / "matrix.jsonl"
    completed = {row["pair"]: row for row in read_lines(ledger)}
    selected = [(mode, cloth_row, entry) for mode, cloth_row in roster for entry in people]

    counter = 0
    for idx, (mode, cloth_row, entry) in enumerate(selected):
        pair = f'{entry["sample_id"]}-{cloth_row["garment_id"]}'
        if pair in completed:
            continue
        if args.max_pairs is not None and counter >= args.max_pairs:
            break
        counter += 1
        cloth_path = args.garments / cloth_row["path"]
        folder = args.people / entry["pair"]
        if sha256(cloth_path) != cloth_row["sha256"] or sha256(folder / "person.png") != entry["input_sha256"]:
            raise ValueError(f"Corrupt holdout image: {pair}")
        with Image.open(cloth_path) as photo:
            cloth = photo.convert("RGBA")
        with Image.open(folder / "person.png") as photo:
            rgb = np.asarray(photo.convert("RGB"))
        points = np.load(folder / "pose33.npy", allow_pickle=False)
        options = dict(select_roi=visible_roi_v53, make_agnostic=apache2_clothing_agnostic_v53)
        base.set_garment(cloth)
        student.set_garment(cloth)
        case = prepare(rgb, parser, lambda _: points, base, args.source, **options)
        fast_case = case if shape == NATIVE else prepare(rgb, parser, lambda _: points, student, args.source, **options)
        seed = int(cloth_row["garment_id"][:14], 16) ^ int(entry["seed"])
        diffusion, _ = infer(base, [case], [{"seed": seed}], 20, 1.5)
        x0,y0,x1,y1 = case["roi"]
        roi_size = (y1-y0,x1-x0)
        truth = base.images(diffusion, [case["active_box"]], [roi_size])[0]
        teach, _, erased, _ = compose(case, truth, parser)
        noise = pack_noise([seed], shape, student.device, student.dtype)
        torch.cuda.synchronize(student.device)
        start = perf_counter()
        prediction = student.euler(noise, student.tensor([fast_case["pixels"]]), student.tensor([fast_case["hint"]]), 3)
        torch.cuda.synchronize(student.device)
        keyframe_ms = (perf_counter() - start) * 1000
        image = student.images(prediction, [fast_case["active_box"]], [roi_size])[0]
        edit, alpha, _, qc = compose(fast_case, image, parser)
        height, width = rgb.shape[:2]
        target = sized_maps(parser(edit), (width, height))
        cloth_mask = (target[..., 4] >= .55) & erased
        try:
            garment_lpips, delta_e = fidelity(edit, cloth_mask, cloth, perceptual, student.device)
        except ValueError:
            garment_lpips, delta_e = 1., 100.
        old = case["old_maps"][..., 1:].sum(axis=-1) >= .5
        new = target[..., 1:].sum(axis=-1) >= .5
        silhouette = 1 - float((old & new).sum() / max(1, int((old | new).sum())))
        perceptual_to_teacher = float(perceptual(image_tensor(edit[y0:y1,x0:x1], student.device),
                                                  image_tensor(teach[y0:y1,x0:x1], student.device)).mean())
        save_id = f"{idx:05d}"
        for label, pixels in (("student", edit), ("teacher", teach), ("alpha", np.rint(alpha * 255).astype(np.uint8))):
            Image.fromarray(pixels).save(output / f"{save_id}-{label}.png")
        result = {"pair": pair, "mode": mode, "person_id": entry["sample_id"], "garment_id": cloth_row["garment_id"],
                  "garment_path": cloth_row["path"], "asset_id": save_id, "keyframe_ms": keyframe_ms,
                  "lpips_to_teacher": perceptual_to_teacher, "garment_lpips": garment_lpips,
                  "garment_delta_e": delta_e, "silhouette_drift": silhouette,
                  "retained_original_clothes_ratio": qc["retained_original_clothes_ratio"],
                  "face_alpha": qc["face_alpha"]}
        append_record(ledger, result)
        completed[pair] = result
        if (idx+1) % 20 == 0:
            print(f"V6.0 holdout matrix {idx+1}/{len(selected)}", flush=True)
    measurements = list(completed.values())
    if len(measurements) < len(selected):
        write_json(output / "progress.json", {"completed": len(measurements), "total": len(selected)})
        return
    groups = {mode: [r for r in measurements if r["mode"] == mode] for mode in ("seen", "unseen")}
    means = {mode: {m: float(np.mean([r[m] if r[m] is not None else 1. for r in entries])) for m in METRICS}
             for mode, entries in groups.items()}
    ratios = {m: means["unseen"][m] / means["seen"][m] if means["seen"][m] > 0
              else (1. if means["unseen"][m] == 0 else None) for m in METRICS}
    failures = [m for m, ratio in ratios.items() if ratio is None or ratio > 1.15]
    has_retention_errors = any(row["retained_original_clothes_ratio"] is None
                               or row["retained_original_clothes_ratio"] >= .05 for row in measurements)
    if has_retention_errors:
        failures.append("retained_original_clothes_ratio_casewise")
    if any(row["face_alpha"] != 0 for row in measurements):
        failures.append("face_alpha")
    p50 = median([row["keyframe_ms"] for row in measurements])
    if p50 > 2500:
        failures.append("l4_latency")
    if args.person_count < 40 or args.unseen_count < 40:
        failures.append("incomplete_holdout_matrix")
    sheet = Image.new("RGB", (4 * 310, 6 * 185), "#181b20")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(random.Random(SEED).sample(groups["unseen"], min(24, len(groups["unseen"])))):
        x,y = index % 4 * 310, index // 4 * 185
        with Image.open(output / f'{row["asset_id"]}-student.png') as photo:
            sheet.paste(ImageOps.pad(photo, (310, 160), color="#181b20"), (x,y))
        draw.text((x+8,y+164), f'{row["person_id"][:16]} · {row["garment_id"][:8]}', fill="white")
    sheet.save(args.archive / "evaluations/unseen-24-overview.jpg", quality=93)
    write_json(args.archive / "evaluations/holdout-matrix-summary.json", {
        "mean_metrics": means, "unseen_to_seen_ratios": ratios, "keyframe_p50_ms": p50,
        "samples": {name: len(entries) for name, entries in groups.items()},
        "gate_failures": failures, "matrix_passed": not failures, "adapter_sha256": sha256(args.lora)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "people", "garments", "source", "weights", "lora"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--person-count", type=int, default=40)
    p.add_argument("--unseen-count", type=int, default=40)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-pairs", type=int)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(p.parse_args())
