"""Prepare native webcam inputs from attributed photos and grouped project Flow jobs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

import cv2
import numpy as np
from PIL import Image
import torch

from training.archive import append_record, read_lines, sha256, write_json
from training.dataset_v30 import add_bulk, chin_only_window, choose_window, warp_image
from training.fashn_v15 import WEBCAM_NATIVE
from training.real_sources_v31 import SemanticParser, phash
from training.teacher_factory import PoseReader


RECORDS = Path("datasets/source_manifest.jsonl")
SOURCE_EXCLUSIONS = Path("datasets/source_review_exclusions.jsonl")
FLOW_VALIDATION_JOB = "v12_vid_07_dramatic_sidelight_folds"
PHOTOGRAPH_LICENSES = {"CC-BY-2.0", "CC-BY-4.0", "CC0-1.0"}
DEPICTIONS = re.compile(r"\b(statue|statuette|sculpture|figurine|mannequin|puppet|painting|waxwork|wax museum|buddha)\b", re.I)
OUTERWEAR = re.compile(r"\b(jacket|sweater|hoodie|sweatshirt|coat|fleece|jumper|knitwear|crewneck)\b", re.I)


def fit_webcam(rgb, points, bounds, category, rng, *, max_shoulder_y=None):
    h, w = rgb.shape[:2]
    left, top, right, bottom = bounds
    observed = rgb[top:bottom, left:right]
    oh, ow = observed.shape[:2]
    points = points.copy()
    points[:, 0] = (points[:, 0] * w - left) / ow
    points[:, 1] = (points[:, 1] * h - top) / oh
    points[:, 2] *= w / ow
    points[((points[:, :2] < 0) | (points[:, :2] > 1)).any(axis=1), 3] = .01
    if points[11:13, 3].min() < .35:
        return None
    webcam_h, webcam_w = WEBCAM_NATIVE
    ratio = webcam_w / webcam_h
    window = chin_only_window(points, (oh, ow), rng) if category == "desk" else None
    if window is None:
        window = choose_window(points, (oh, ow), WEBCAM_NATIVE, 0 if category == "desk" else 1, rng)
    x, y, width, height = window
    width = min(width, ow, oh * ratio)
    height = width / ratio
    shoulders = points[11:13, :2] * (ow, oh)
    if max_shoulder_y is not None:
        y = max(y, float(shoulders[:, 1].mean()) - max_shoulder_y * height)
    x = float(np.clip(x, max(0., shoulders[:, 0].max() - width), min(ow - width, shoulders[:, 0].min())))
    y = float(np.clip(y, max(0., shoulders[:, 1].max() - .92 * height), min(oh - height, shoulders[:, 1].min())))
    if not (0 <= x <= ow - width + .01 and 0 <= y <= oh - height + .01):
        return None
    transform = np.float32([[width / webcam_w, 0, x + .5 * (width / webcam_w - 1)],
                            [0, height / webcam_h, y + .5 * (height / webcam_h - 1)]])
    points[:, :2] = (points[:, :2] * (ow, oh) - (x, y)) / (width, height)
    points[:, 2] *= ow / width
    points[((points[:, :2] < 0) | (points[:, :2] > 1)).any(axis=1), 3] = .01
    if max_shoulder_y is not None and points[11:13, 1].mean() > max_shoulder_y + .01:
        return None
    span = float(np.linalg.norm((points[11, :2] - points[12, :2]) * (1., 1. / ratio)))
    if points[11:13, 3].min() < .35 or not .20 <= span <= .89:
        return None
    if category == "desk" and (span < .42 or (points[0, 3] > .25 and points[23:25, 3].min() > .35)):
        return None
    return warp_image(observed, transform, WEBCAM_NATIVE), points, (left + x, top + y, width, height)


def original_bounds(row, size):
    if "crop_xyxy" not in row:
        return (0, 0, *size)
    x0, y0, x1, y1 = row["crop_xyxy"]
    scale = min(size[0] / (x1 - x0), size[1] / (y1 - y0))
    w, h = round((x1 - x0) * scale), round((y1 - y0) * scale)
    left, top = (size[0] - w) // 2, (size[1] - h) // 2
    return left, top, left + w, top + h


def source_crops(root):
    photos = root / "v30"
    data = photos / "datasets"
    held = set(json.loads((data / "v40_heldout_groups.json").read_text())["groups"])
    valid = read_lines(data / "open_images_validation.jsonl")
    held_authors = {row["job_id"] for row in valid}
    for row in valid + read_lines(data / "open_images_train.jsonl"):
        if (row["source_kind"] != "licensed_photo" or row["license"] not in PHOTOGRAPH_LICENSES
                or not row.get("attribution") or row["job_id"] in held or DEPICTIONS.search(row["title"])
                or (row["split"] == "train" and row["job_id"] in held_authors)):
            continue
        folder = photos / row["pair"]
        person = folder / row["person_name"]
        if person.is_file() and (folder / "pose33.npy").is_file():
            yield row, person, folder / "pose33.npy"
    raw = root / "datasets/flow_v12_assets/extracted_frames_576x864"
    for row in read_lines(root / "v20/datasets/flow_source_pool.jsonl"):
        if row["split"] not in ("train", "val") or "_vid_" not in row["job_id"] or row.get("frame_index") is None:
            continue
        split = "val" if row["job_id"] == FLOW_VALIDATION_JOB else row["split"]
        path = raw / row["file"]
        if path.is_file():
            yield dict(row, split=split), path, None


def eligible_sources(archive):
    rejected = {record["sample_id"] for record in read_lines(archive / SOURCE_EXCLUSIONS)}
    return [record for record in read_lines(archive / RECORDS)
            if record["sample_id"] not in rejected and not DEPICTIONS.search(record.get("title", ""))]


def prepare(root, archive):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    recorder = archive / RECORDS
    archived = read_lines(recorder)
    existing = eligible_sources(archive)
    done = {row["sample_id"] for row in archived}
    used = {row["parent_sha256"] for row in archived}
    groups = {row["job_id"]: row["split"] for row in existing}
    counts = Counter((row["split"], row["category_v50"]) for row in existing)
    limits = {"train": {"desk": 680, "bulk": 620, "flow": 355},
              "val": {"desk": 45, "bulk": 45, "flow": 48}}
    held_hashes = {sha256(path) for directory in (root / "datasets/blind_test_6",
                   root / "v40/evaluations/live_closeup_gate") for path in directory.glob("*") if path.is_file()}
    for row in read_lines(root / "v20/datasets/flow_source_pool.jsonl"):
        if row["split"] == "blind_video_test":
            held_hashes.add(row["input_sha256"])
    held_phashes = set()
    for folder in (root / "datasets/blind_test_6", root / "v40/evaluations/live_closeup_gate"):
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                with Image.open(path) as im:
                    held_phashes.add(phash(np.asarray(im.convert("RGB"))))
    rejected = Counter()
    poses, parser = PoseReader(), SemanticParser()
    for row, path, pose_file in source_crops(root):
        sample, split = row["sample_id"], row["split"]
        if sample in done or groups.get(row["job_id"], split) != split:
            continue
        flow = row["source_kind"] == "flow_photoreal"
        if all(counts[split, bucket] >= limits[split][bucket] for bucket in (("flow",) if flow else ("desk", "bulk"))):
            continue
        parent = sha256(path)
        if parent in held_hashes or parent in used:
            rejected["duplicate_or_held_out"] += 1
            continue
        if parent != row["input_sha256"]:
            rejected["source_checksum"] += 1
            continue
        with Image.open(path) as photo:
            bounds = original_bounds(row, photo.size)
            rgb = np.asarray(photo.convert("RGB"))
        fingerprint = phash(rgb)
        if any((fingerprint ^ candidate).bit_count() <= 5 for candidate in held_phashes):
            rejected["blind_near_duplicate"] += 1
            continue
        points = poses(rgb) if pose_file is None else np.load(pose_file, allow_pickle=False)
        if points is None or points[11:13, 3].min() < .35:
            rejected["shoulders"] += 1
            continue
        seed = int(parent[:16], 16) % (2**63 - 1)
        rng = random.Random(seed)
        arm_up = bool(((points[13:17, 3] >= .48) & (points[13:17, 1] <= points[11:13, 1].mean() + .055)).any())
        outerwear = bool(OUTERWEAR.search(row.get("title", "")))
        corrupt = not (flow or outerwear or arm_up) and seed % 4 == 0
        category = "flow" if flow else "bulk" if outerwear or arm_up or corrupt else "desk"
        if counts[split, category] >= limits[split][category]:
            continue
        prepared = fit_webcam(rgb, points, bounds, category, rng)
        if prepared is None:
            rejected["native_crop"] += 1
            continue
        person, points, window = prepared
        if corrupt:
            parse = parser(person)
            h, w = person.shape[:2]
            head = cv2.resize(np.maximum(parse[1], parse[3]), (w, h))
            pose = torch.zeros((1, 10, h, w))
            pose[0, 9] = torch.from_numpy(head)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                augmented, changed = add_bulk(torch.from_numpy(person).permute(2, 0, 1)[None].float() / 255,
                                              torch.from_numpy(points)[None], torch.zeros((1, 5, h, w)), pose, 1.)
            if float(changed.mean()) < .008:
                rejected["outerwear_augmentation_too_small"] += 1
                continue
            person = augmented[0].permute(1, 2, 0).mul(255).round().byte().numpy()
        folder = archive / "datasets/inputs" / sample
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(person).save(folder / "person.png")
        np.save(folder / "pose33.npy", points)
        append_record(recorder, {**row, "category_v50": category, "augmented_outerwear": corrupt,
                                 "pair": folder.relative_to(archive).as_posix(), "person_name": "person.png",
                                 "parent_sha256": parent, "input_sha256": sha256(folder / "person.png"),
                                 "native_shape": list(WEBCAM_NATIVE), "native_crop_xywh": window, "seed": seed})
        used.add(parent)
        done.add(sample)
        groups[row["job_id"]] = split
        counts[split, category] += 1
        if len(done) % 100 == 0:
            print(f"Native webcam inputs {len(done)} {dict(counts)}", flush=True)
    write_json(archive / "datasets/source_summary.json", {"counts": {f"{a}/{b}": n for (a, b), n in counts.items()},
               "archived_candidates": len(done), "excluded_from_labeling": len(done) - sum(counts.values()),
               "rejected": dict(rejected), "held_out_flow_frames": 96})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts_archive"))
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v50"))
    args = p.parse_args()
    prepare(args.root, args.archive)
