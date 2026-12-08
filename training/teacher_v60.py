"""Native Teacher labeling and per-pair quality control for V6.0 garments."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256 as digest
from pathlib import Path
import random
from time import perf_counter

import cv2
import lpips
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
import torch

from engine.livemirror_engine import sized_maps
from training.agnostic_v53 import _nearest_samples, apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import SEED, append_record, read_lines, sha256, write_json
from training.evaluate_agnostic_v52 import prepare
from training.evaluate_agnostic_v53 import compose, infer, quality_failures
from training.fashn_v15 import BASE_SHA256, FashnV15
from training.garment_shape_v60 import garment_shape, structured_old_clothes
from training.garments_v60 import active_catalog
from training.hardware import v531_cuda_profile
from training.plan_pairs_v60 import PLAN
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import GARMENT
from training.teacher_v53 import archive_pair


LEDGER = Path("datasets/teacher-labels.jsonl")
CALIBRATION = Path("evaluations/teacher-fidelity-calibration.json")
UNSEEN = Path("evaluations/validation-unseen-labels.jsonl")
REQUIRED = {"train": 2500, "val": 300}


def print_mask(image, cloth):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    details = np.linalg.norm(lab - cv2.GaussianBlur(lab, (0, 0), 4.), axis=-1)
    eroded = cv2.erode(cloth.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return (details > 12) & eroded


def seam_rgb(original, output, erased, alpha, original_parse, target_parse):
    old_background = original_parse[..., 0] >= .65
    new_background = target_parse[..., 0] >= .65
    reference = ~erased & old_background & new_background
    if not reference.any():
        return 0.
    distance, nearest = _nearest_samples(reference)
    inside_seam = erased & new_background & (distance <= 4.) & (alpha > .05)
    if not inside_seam.any():
        return 0.
    color = cv2.GaussianBlur(output.astype(np.float32).mean(axis=2), (5, 5), 1.)
    jump = color[inside_seam] - color.ravel()[nearest[inside_seam]]
    native_edges = old_background[inside_seam]
    if native_edges.any():
        source = cv2.GaussianBlur(original.astype(np.float32).mean(axis=2), (5, 5), 1.)
        natural_step = source[inside_seam] - source.ravel()[nearest[inside_seam]]
        # Real scene edges such as door frames and mortar remain in the first
        # term. Measure only the brightness step added by the edit there.
        jump[native_edges] -= natural_step[native_edges]
    jump = np.abs(jump)
    return float(np.quantile(jump, .95))


def black_pad_spill(original, raw, composited, alpha, target_clothes, garment):
    """Count wide zero-padding spill attached to an active crop's top/bottom."""
    rgba = np.asarray(garment.convert("RGBA"))
    visible = rgba[..., 3] >= 192
    dark_garment = bool(np.quantile(rgba[..., :3][visible].mean(axis=1), .25) < 42) if visible.any() else True
    raw_brightness = raw.max(axis=-1)
    affected = (raw_brightness <= 26) & (composited.max(axis=-1) <= 32) & (
        original.mean(axis=-1) >= 48) & (alpha >= .25)
    if dark_garment:
        affected &= target_clothes < .35
    height, width = affected.shape
    _, labels, components, _ = cv2.connectedComponentsWithStats(affected.astype(np.uint8), connectivity=8)
    # A patch of dark fabric can be broad and touch the crop edge. Padding
    # spill contains a substantial near-zero core even after resizing.
    black_cores = np.bincount(labels[affected & (raw_brightness <= 4)], minlength=len(components))
    total = 0
    edge_gap = max(3, round(.015 * height))
    for label, (_, y, w, h, size) in enumerate(components[1:], start=1):
        touches_pad = y <= edge_gap or y+h >= height-edge_gap
        if (touches_pad and w >= .30 * width and h >= max(5, round(.025*height))
                and size >= max(80, round(.012*width*height)) and black_cores[label] >= .20 * size):
            total += int(size)
    return total


def cloth_patch(rgb, mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if min(w, h) < 20:
        raise ValueError("Garment mask too small")
    crop = np.where(mask[..., None], rgb, 127)[y:y+h, x:x+w]
    return cv2.resize(crop, (192, 192), interpolation=cv2.INTER_AREA)


def fidelity(target_rgb, target_mask, garment, perceptual, device):
    cloth = np.asarray(garment.convert("RGBA"))
    mask = cloth[..., 3] >= 192
    a = cloth_patch(cloth[..., :3], mask)
    b = cloth_patch(target_rgb, target_mask)
    pair = torch.from_numpy(np.stack((a, b))).permute(0, 3, 1, 2).to(device, torch.float32) / 127.5 - 1
    distance = float(perceptual(pair[:1], pair[1:]).item())
    # Compare robust fabric color in Lab so a specular region or a small print
    # cannot move the estimate for the whole garment.
    expected = np.median(rgb2lab(cloth[..., :3][mask][::8].reshape(-1, 1, 3)), axis=0)
    actual = np.median(rgb2lab(target_rgb[target_mask][::8].reshape(-1, 1, 3)), axis=0)
    return distance, float(deltaE_ciede2000(expected, actual).item())


def evaluate(case, rendered, parser, garment, metric, device, thresholds=None, category=None):
    output, alpha, erased, qc = compose(case, rendered, parser)
    height, width = output.shape[:2]
    target = sized_maps(parser(output), (width, height))
    fabric = (target[..., 4] >= .55) & erased
    fabric = cv2.erode(fabric.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) != 0
    original = case["rgb"]
    qc["disocclusion_seam_rgb"] = seam_rgb(original, output, erased, alpha, case["old_maps"], target)
    x0, y0, x1, y1 = case["roi"]
    roi = np.s_[y0:y1, x0:x1]
    qc["black_padding_spill_pixels"] = black_pad_spill(
        original[roi], np.asarray(rendered), output[roi], alpha[roi], target[roi][..., 4], garment)
    old_clothes = (case["old_maps"][..., 4] >= .50) & erased
    same = cv2.absdiff(original, output).max(axis=-1) <= 5
    qc["unchanged_original_clothes_ratio"] = (
        float((old_clothes & (target[..., 4] >= .35) & same).sum() / old_clothes.sum()) if old_clothes.any() else None)
    if category is not None:
        qc["garment_shape"] = garment_shape(case, target, category)
        # Low structured support cannot clear a visible original collar or print.
        qc["structured_original_clothes_ratio"] = structured_old_clothes(original, output, old_clothes)
    reasons = []
    if qc["disocclusion_seam_rgb"] > 12:
        reasons.append("disocclusion_seam")
    if qc["black_padding_spill_pixels"]:
        reasons.append("black_padding_spill")
    try:
        qc["garment_lpips"], qc["garment_delta_e"] = fidelity(output, fabric, garment, metric, device)
    except ValueError:
        qc["garment_lpips"] = qc["garment_delta_e"] = None
        reasons.append("garment_fidelity_unavailable")
    if thresholds and qc["garment_lpips"] is not None:
        for name, limit in thresholds.items():
            if qc[name] > limit:
                reasons.append(name)
    qc["additional_rejections"] = reasons
    return output, alpha, erased, qc


def quality_pair(*args, **kwargs):
    output, alpha, mask, qc = evaluate(*args, **kwargs)
    qc["additional_rejections"].extend(qc.get("garment_shape", {}).get("strong_mismatch_reasons", ()))
    return output, alpha, mask, qc


def calibration_rows(rows):
    by_category = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            by_category[row["garment_category"]].append(row)
    rng = random.Random(SEED)
    for items in by_category.values():
        rng.shuffle(items)
    lineup = [items[i] for i in range(24) for items in by_category.values() if i < len(items)]
    return lineup[:200]


def unseen_rows(rows, garments, *, development=False, final_jobs=()):
    # Disjoint from optimization data on both axes. These pairs are references
    # for the checkpoint gate, and never enter the training-label ledger.
    people = {row["person_id"]: row for row in rows if row["split"] == "val" and row["job_id"] not in final_jobs}
    assigned = {row["garment_id"] for row in rows}
    if development:
        heldout = [row for row in garments if row["split"] == "train" and row["garment_id"] not in assigned]
    else:
        heldout = [row for row in garments if row["split"] == "heldout"]
    rng = random.Random(SEED + 77)
    output = []
    count = min(24, len(heldout), len(people))
    if count < 8:
        raise ValueError("Fewer than eight disjoint development pairs remain")
    for old, cloth in zip(rng.sample(list(people.values()), count), rng.sample(heldout, count), strict=True):
        new = digest(f'{old["person_id"]}:{cloth["garment_id"]}'.encode()).hexdigest()
        output.append({**old, "sample_id": new, "split": "unseen_eval", "garment_id": cloth["garment_id"],
                       "garment_category": cloth["category"], "garment_path": cloth["path"],
                       "garment_sha256": cloth["sha256"], "seed": int(new[:16], 16) % (2**63 - 1),
                       "development_eval": development})
    return output


@torch.inference_mode()
def run(args):
    import json

    hardware = v531_cuda_profile(args.device)
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("V6.0 Teacher requires the pinned FASHN base")
    feasibility = json.loads((args.archive / "evaluations/v60-feasibility.json").read_text())
    if not feasibility.get("provisional_serving_canvas_hw"):
        raise ValueError("V6.0 requires a feasibility measurement before Teacher labeling")
    if not json.loads((args.garments / "summary.json").read_text()).get("phase2_ready"):
        raise ValueError("The V6.0 garment-library gate has not passed")
    rows = read_lines(args.plan or args.archive / PLAN)
    tissue = active_catalog(args.garments) if args.pad_mode != "zero" else read_lines(args.garments / "manifest.jsonl")
    train_ids = {r["garment_id"] for r in tissue if r["split"] == "train"}
    if not rows or any(row["garment_id"] not in train_ids for row in rows):
        raise ValueError("Teacher plan violates the garment holdout")
    ledger = LEDGER if args.shards == 1 else Path(f"datasets/teacher-labels-{args.shard_index:02d}.jsonl")
    current = read_lines(args.archive / ledger)
    if any(row.get("pad_mode") != args.pad_mode for row in current):
        raise ValueError("Teacher ledger belongs to a different conditioning profile")
    done = {row["sample_id"] for row in current}
    if args.shards > 1:
        done.update(row["sample_id"] for row in read_lines(args.archive / LEDGER) if row.get("pad_mode") == args.pad_mode)
    accepted = Counter(row["split"] for row in current if row["accepted"])
    known_garments = {row["garment_id"] for row in current if row["accepted"] and row["split"] == "train"}
    with Image.open(GARMENT) as cloth:
        model = FashnV15(args.weights, cloth.convert("RGBA"), args.device, source=str(args.source), pad_mode=args.pad_mode)
    pose = model.detector.pose_estimation
    providers = [session.get_providers()[0] for session in (pose.session_det, pose.session_pose)]
    if providers != ["CUDAExecutionProvider"] * 2 and not (args.allow_cpu_pose and providers == ["CPUExecutionProvider"] * 2):
        raise RuntimeError(f"Native Teacher requires CUDA pose inference: {providers}")
    parser, metric = SemanticParser(), lpips.LPIPS(net="alex").to(model.device).eval()
    batch_size = args.batch or hardware["default_teacher_batch"]
    calibration = args.archive / CALIBRATION
    cached = args.archive / "evaluations/calibration_raw"
    cached.mkdir(parents=True, exist_ok=True)

    def batches(records):
        groups = defaultdict(list)
        for row in records:
            groups[row["garment_id"]].append(row)
        garments = list(groups)
        random.Random(SEED + 7).shuffle(garments)
        for identifier in garments:
            group = groups[identifier]
            garment_path = args.garments / group[0]["garment_path"]
            if sha256(garment_path) != group[0]["garment_sha256"]:
                raise ValueError(f"Garment SHA-256 mismatch for {identifier}")
            with Image.open(garment_path) as actual:
                cloth = actual.convert("RGBA")
            model.set_garment(cloth)
            for first in range(0, len(group), batch_size):
                records = group[first:first + batch_size]
                cases, generated = [], []
                for row in records:
                    input_root = args.archive if row.get("reserve_v60") else args.people
                    folder = input_root / row["pair"]
                    path = folder / "person.png"
                    if sha256(path) != row["input_sha256"]:
                        raise ValueError(f"Input SHA-256 mismatch for {row['person_id']}")
                    with Image.open(path) as photo:
                        rgb = np.asarray(photo.convert("RGB"))
                    keypoints = np.load(folder / "pose33.npy", allow_pickle=False)
                    case = prepare(rgb, parser, lambda _: keypoints, model, args.source,
                                   select_roi=visible_roi_v53, make_agnostic=apache2_clothing_agnostic_v53)
                    case["pad_mode"] = args.pad_mode
                    cases.append(case)
                    path = cached / f"{row['sample_id']}.png"
                    if path.is_file():
                        with Image.open(path) as image:
                            generated.append(image.copy())
                    else:
                        generated.append(None)
                missing = [i for i, output in enumerate(generated) if output is None]
                if missing:
                    rendered, _ = infer(model, [cases[i] for i in missing], [records[i] for i in missing], 20, 1.5)
                    images = model.images(rendered, [cases[i]["active_box"] for i in missing],
                                          [(cases[i]["roi"][3]-cases[i]["roi"][1], cases[i]["roi"][2]-cases[i]["roi"][0])
                                           for i in missing])
                    for i, image in zip(missing, images, strict=True):
                        generated[i] = image
                yield cloth, records, cases, generated

    if not calibration.is_file():
        if args.shards > 1:
            raise ValueError("Calibrate the shared preprocessing profile before starting independent shards")
        measurements = []
        for cloth, records, cases, images in batches(calibration_rows(rows)):
            for row, case, image in zip(records, cases, images, strict=True):
                path = cached / f"{row['sample_id']}.png"
                if not path.is_file():
                    temporary = path.with_suffix(".tmp")
                    image.save(temporary, format="PNG")
                    temporary.replace(path)
                qc = quality_pair(case, image, parser, cloth, metric, model.device,
                                  category=row["garment_category"] if args.pad_mode != "zero" else None)[-1]
                measured = quality_failures(qc, background_floor=35, retained_ceiling=.03) + qc["additional_rejections"]
                measurements.append({"sample_id": row["sample_id"], "garment_id": row["garment_id"], "qc": qc,
                                     "raw_sha256": sha256(path), "valid_for_calibration": not measured})
            if len(measurements) % 10 < len(records):
                print(f"V6.0 calibration {len(measurements)}/200", flush=True)
        eligible = [row["qc"] for row in measurements if row["valid_for_calibration"]]
        if len(eligible) < 40:
            raise ValueError(f"Only {len(eligible)} of the first 200 renders were usable to calibrate garment thresholds")
        thresholds = {name: float(np.quantile([q[name] for q in eligible], .95))
                      for name in ("garment_lpips", "garment_delta_e")}
        write_json(calibration, {"thresholds": thresholds, "distribution": measurements, "hardware": hardware,
                                 "pad_mode": args.pad_mode,
                                 "calibration_policy": "95th percentile among the 200 provisional geometry-QC samples"})
    selection = json.loads(calibration.read_text())
    if selection.get("pad_mode", "zero") != args.pad_mode:
        raise ValueError("Teacher thresholds belong to a different preprocessing profile")
    thresholds = selection["thresholds"]
    print(f"V6.0 Teacher {hardware} batch={batch_size} thresholds={thresholds}", flush=True)
    if args.calibrate_only:
        return
    eligible_rows = [row for row in rows[args.shard_index::args.shards] if row["sample_id"] not in done]
    for cloth, records, cases, images in batches(eligible_rows[:args.max_pairs]):
        stage = perf_counter()
        for row, case, image in zip(records, cases, images, strict=True):
            compose_pair = partial(quality_pair, garment=cloth, metric=metric, device=model.device, thresholds=thresholds,
                                   category=row["garment_category"] if args.pad_mode != "zero" else None)
            result = archive_pair(args.archive, row, case, image, parser, run_tag="v60",
                                  print_mask=print_mask, compose_pair=compose_pair)
            result.update(teacher_gpu=hardware["gpu"], teacher_dtype=hardware["dtype"], teacher_revision="v60")
            append_record(args.archive / ledger, result)
            done.add(row["sample_id"])
            if result["accepted"]:
                accepted[row["split"]] += 1
                if row["split"] == "train":
                    known_garments.add(row["garment_id"])
        if len(done) % 10 < len(records):
            print(f"V6.0 Teacher {len(done)}/{len(rows)} accepted={dict(accepted)} "
                  f"garments={len(known_garments)} serialization_s={perf_counter()-stage:.2f}", flush=True)
    if args.shards > 1 or args.max_pairs is not None:
        return
    passed = all(accepted[split] >= goal for split, goal in REQUIRED.items()) and len(known_garments) >= 200
    write_json(args.archive / "datasets/teacher-summary.json", {"accepted": accepted, "distinct_train_garments": len(known_garments),
               "target_met": accepted["train"] >= 4000 and len(known_garments) >= 250 and accepted["val"] >= 300,
               "passed": passed, "hardware": hardware, "input_pairs": len(rows)})
    if not passed:
        raise ValueError(f"V6.0 minimum accepted-pair quota unavailable: {dict(accepted)} and {len(known_garments)} garments")
    unseen_history = {row["sample_id"] for row in read_lines(args.archive / UNSEEN)}
    final_jobs = ()
    if args.pad_mode != "zero":
        from training.evaluate_v60 import person_selection

        final_jobs = {row["job_id"] for row in person_selection(read_lines(args.people / "datasets/v531_source_manifest.jsonl"), 40)}
    references = [row for row in unseen_rows(rows, tissue, development=args.pad_mode != "zero", final_jobs=final_jobs)
                  if row["sample_id"] not in unseen_history]
    for cloth, records, cases, images in batches(references):
        for row, case, image in zip(records, cases, images, strict=True):
            compose_pair = partial(quality_pair, garment=cloth, metric=metric, device=model.device,
                                   category=row["garment_category"] if args.pad_mode != "zero" else None)
            result = archive_pair(args.archive, row, case, image, parser, run_tag="v60_eval",
                                  print_mask=print_mask, compose_pair=compose_pair)
            append_record(args.archive / UNSEEN, result)
    print(f"V6.0 Teacher complete: {dict(accepted)}, {len(known_garments)} accepted training garments", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "weights", "source", "people", "garments"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int)
    p.add_argument("--pad-mode", choices=("zero", "white_replicate"), default="zero")
    p.add_argument("--plan", type=Path)
    p.add_argument("--calibrate-only", action="store_true")
    p.add_argument("--allow-cpu-pose", action="store_true")
    p.add_argument("--shards", type=int, choices=(1, 2), default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--max-pairs", type=int)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = p.parse_args()
    if not 0 <= args.shard_index < args.shards or (args.max_pairs is not None and args.max_pairs < 1):
        p.error("Use a valid shard index and a positive per-run pair limit")
    run(args)
