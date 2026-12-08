"""Curate V5.3.1 webcam crops with torso framing and strict holdout isolation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image

from training.agnostic_v52 import in_frame
from training.archive import append_record, read_lines, sha256, write_json
from training.dataset_v30 import choose_window, warp_image
from training.evaluate_agnostic_v53 import IDS_V53
from training.evaluate_agnostic_v532 import GATE_V532
from training.fashn_v15 import WEBCAM_NATIVE
from training.prepare_webcam_v50 import fit_webcam, original_bounds, source_crops
from training.prepare_webcam_v51 import authentic_bulk, source_allowed, verify_photo
from training.real_sources_v31 import SemanticParser, phash
from training.teacher_factory import PoseReader


MANIFEST_V53 = Path("datasets/v531_source_manifest.jsonl")
# Reserve additional verified candidates to absorb pixel/Teacher rejection.
TARGETS = {"train": {"desk_chest": 510, "desk_tight": 90, "bulk": 540, "flow": 302},
           "val": {"desk_chest": 34, "desk_tight": 6, "bulk": 35, "flow": 26}}


def require_entry_gate(archive):
    receipt = archive / GATE_V532
    if not receipt.is_file():
        raise RuntimeError("V5.3.2 CPU recomposition has not produced a release receipt")
    gate = json.loads(receipt.read_text())
    if (gate.get("revision") != "v532" or not gate.get("automatic_gate_passed") or not gate.get("seam_step_under_5")
            or not gate.get("visual_gate_passed") or not gate.get("phase2_approved")):
        raise RuntimeError("V5.3.2 entry gate has not cleared both visual and numerical checks")
    return gate


def desk_frame(rgb, points, bounds, category, rng):
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = bounds
    observed = rgb[y0:y1, x0:x1]
    oh, ow = observed.shape[:2]
    logical = points.copy()
    logical[:, :2] = (points[:, :2] * (width, height) - (x0, y0)) / (ow, oh)
    logical[~in_frame(logical[:, :2]), 3] = .01
    if logical[11:13, 3].min() < .35:
        return None
    shoulders = logical[11:13, :2] * (ow, oh)
    shoulder_y = shoulders[:, 1].mean()
    span = float(np.linalg.norm(shoulders[0] - shoulders[1]))
    webcam_h, webcam_w = WEBCAM_NATIVE
    aspect = webcam_w / webcam_h
    chest = category == "desk_chest"
    for _ in range(8):
        left, top, crop_w, _ = choose_window(logical, (oh, ow), WEBCAM_NATIVE, 1 if chest else 0, rng)
        crop_w = min(crop_w, ow, oh * aspect)
        crop_h = crop_w / aspect
        left_min = max(0., shoulders[:, 0].max() - crop_w)
        left_max = min(ow - crop_w, shoulders[:, 0].min())
        top_min = max(0., shoulders[:, 1].max() - .94 * crop_h,
                      shoulder_y + (.75 if chest else .58) * span - crop_h)
        top_max = min(oh - crop_h, shoulders[:, 1].min())
        if chest:
            top_min = max(top_min, shoulder_y - .45 * crop_h)
        else:
            top_max = min(top_max, shoulder_y + .75 * span - crop_h - .01)
        if left_min > left_max or top_min > top_max:
            continue
        left, top = float(np.clip(left, left_min, left_max)), float(np.clip(top, top_min, top_max))
        transformed = logical.copy()
        transformed[:, :2] = (logical[:, :2] * (ow, oh) - (left, top)) / (crop_w, crop_h)
        transformed[:, 2] *= width / crop_w
        transformed[~in_frame(transformed[:, :2]), 3] = .01
        sx, sy = crop_w / webcam_w, crop_h / webcam_h
        inverse = np.float32(((sx, 0, left + (sx - 1) / 2), (0, sy, top + (sy - 1) / 2)))
        return (warp_image(observed, inverse, WEBCAM_NATIVE), transformed,
                (x0 + left, y0 + top, crop_w, crop_h), float(span / crop_h))
    return None


def holdout_fingerprints(root, archive):
    photos = root / "datasets/blind_test_6"
    known = [photos / (name + ".png") for name in ("front", "side", "arm", "contrast", "crossed", "turn40")]
    live = root / "v40/evaluations/live_closeup_gate"
    known.extend(live / name for name in ("normal_indoor_shirt.jpg", "wide_outerwear.jpg"))
    flow_pool = root / "datasets/flow_v12_assets/extracted_frames_576x864"
    flow = [r for r in read_lines(root / "v20/datasets/flow_source_pool.jsonl") if r["split"] == "blind_video_test"]
    if len(flow) != 96:
        raise ValueError(f"Expected 96 blind Flow parents, found {len(flow)}")
    known.extend(flow_pool / r["file"] for r in flow)
    gate_rows = json.loads((archive / "datasets/ab_inputs.json").read_text())
    known.extend(archive / r["input"] for r in gate_rows)
    hashes, fingerprints = {r["input_sha256"] for r in flow}, set()
    for path in known:
        hashes.add(sha256(path))
        with Image.open(path) as image:
            fingerprints.add(phash(np.asarray(image.convert("RGB"))))
    return hashes, fingerprints


def prepare(root, archive, *, validation_topup=False):
    cv2.setNumThreads(1)
    held_hashes, held_phashes = holdout_fingerprints(root, archive)
    manifest = archive / MANIFEST_V53
    history = read_lines(manifest)
    seen = {row["sample_id"] for row in history} | set(IDS_V53)
    used = {row["parent_sha256"] for row in history}
    groups = {row["job_id"]: row["split"] for row in history}
    counts = Counter((row["split"], row["category_v53"]) for row in history)
    rejected = Counter()
    parser, detector = SemanticParser(), PoseReader()
    for row, path, pose_path in source_crops(root):
        sample = row["sample_id"]
        split, job = row["split"], row["job_id"]
        if validation_topup:
            # Only whole, previously unused licensed-photo groups can move
            # into validation. Existing training samples retain their split.
            if split != "train" or row["source_kind"] != "licensed_photo" or groups.get(job, "val") != "val":
                continue
            split = "val"
            row = {**row, "split": "val", "split_provenance": "unused_licensed_author_group"}
        if sample in seen or split not in TARGETS or groups.get(job, split) != split or not source_allowed(row):
            continue
        parent = sha256(path)
        if parent != row["input_sha256"] or parent in held_hashes | used:
            rejected["parent_hash"] += 1
            continue
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
            bounds = original_bounds(row, image.size)
        parent_fingerprint = phash(rgb)
        if any((parent_fingerprint ^ known).bit_count() <= 5 for known in held_phashes):
            rejected["parent_phash"] += 1
            continue
        points = detector(rgb) if pose_path is None else np.load(pose_path, allow_pickle=False)
        if points is None or points[11:13, 3].min() < .35:
            rejected["shoulder_visibility"] += 1
            continue
        seed = int(parent[:16], 16) % (2**63 - 1)
        flow = row["source_kind"] == "flow_photoreal"
        candidates = ("bulk",) if validation_topup else ("flow",) if flow else ("bulk", "desk_tight", "desk_chest")
        for category in candidates:
            if not validation_topup and counts[split, category] >= TARGETS[split][category]:
                continue
            rng = random.Random(seed)
            if category.startswith("desk"):
                crop = desk_frame(rgb, points, bounds, category, rng)
            else:
                result = fit_webcam(rgb, points, bounds, category, rng, max_shoulder_y=.59)
                crop = (*result, None) if result is not None else None
            if crop is None:
                continue
            active, landmarks, window, span_y = crop
            fp = phash(active)
            if any((fp ^ known).bit_count() <= 5 for known in held_phashes):
                rejected["crop_phash"] += 1
                continue
            parse, stats, reason = verify_photo(active, parser)
            if reason:
                rejected[reason] += 1
                continue
            if category == "bulk" and not authentic_bulk(landmarks, parse, row.get("title", "")):
                continue
            folder = archive / "datasets/v531_inputs" / sample
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(active).save(folder / "person.png")
            digest = sha256(folder / "person.png")
            if digest in held_hashes:
                (folder / "person.png").unlink()
                rejected["crop_hash"] += 1
                continue
            np.save(folder / "pose33.npy", landmarks)
            append_record(manifest, {**row, "pair": folder.relative_to(archive).as_posix(), "parent_sha256": parent,
                          "input_sha256": digest, "category_v53": category, "seed": seed,
                          "source_window_xywh": window, "shoulder_y": float(landmarks[11:13, 1].mean()),
                          "span_y": span_y, "skin_qc": stats, "active_phash": f"{fp:016x}"})
            seen.add(sample)
            used.add(parent)
            groups[job] = split
            counts[split, category] += 1
            if sum(counts.values()) % 100 == 0:
                print(f"V5.3.1 verified inputs {sum(counts.values())}", flush=True)
            break
        if validation_topup and sum(counts["val", cat] for cat in TARGETS["val"]) >= sum(TARGETS["val"].values()):
            break
        if not validation_topup and all(counts[s, cat] >= limit for s, quotas in TARGETS.items() for cat, limit in quotas.items()):
            break
    totals = {s: sum(counts[s, cat] for cat in TARGETS[s]) for s in TARGETS}
    write_json(archive / "datasets/v531_source_summary.json", {"counts": {f"{s}/{k}": n for (s, k), n in counts.items()},
               "totals": totals, "rejected": dict(rejected), "holdout_phashes": len(held_phashes), "overlays": 0})
    if totals["train"] < 1250 or totals["val"] < 90:
        raise ValueError(f"Insufficient V5.3.1 authentic input candidates: {totals}")
    for split in TARGETS:
        chest, tight = counts[split, "desk_chest"], counts[split, "desk_tight"]
        if not tight or not chest or abs(tight - .15 * (chest + tight)) >= 1.:
            raise ValueError(f"Desk split must be 85/15 to whole-image precision: {split}={chest}/{tight}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts_archive"))
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive/v53"))
    parser.add_argument("--validation-topup", action="store_true", help="Fill a remaining validation gap from unused licensed author groups")
    args = parser.parse_args()
    prepare(args.root, args.archive, validation_topup=args.validation_topup)
