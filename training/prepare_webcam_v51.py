"""Stage only photoreal source crops and their exact centered fast-canvas framing."""
import argparse
from collections import Counter
from pathlib import Path
import random
import re

import cv2
import numpy as np
from PIL import Image

from training.archive import append_record, read_lines, sha256, write_json
from training.fashn_v15 import FAST, fit_canvas
from training.prepare_webcam_v50 import fit_webcam, original_bounds, source_crops
from training.real_sources_v31 import SemanticParser, phash
from training.teacher_factory import PoseReader


MANIFEST = Path("datasets/source_manifest.jsonl")
BLACKLIST = ("oi-ea2ae6d58fcae323", "oi-d29129dca0db2b", "oi-e90b7ec972104f48")
DEPICTIONS = re.compile(r"\b(statue|statuette|sculpture|figurine|mannequin|puppet|painting|waxwork|wax museum|"
                        r"buddha|bodhisattva|temple|bronze|marble|bust|relief|monument|doll|toy|sketch|drawing|"
                        r"illustration|engraving|vintage|historical)\b", re.I)
OUTERWEAR = re.compile(r"\b(sweater|hoodie|coat|jacket|fleece|jumper|cardigan|sweatshirt|long[ -]sleeve)\b", re.I)


def source_allowed(row):
    return not row["sample_id"].startswith(BLACKLIST) and not DEPICTIONS.search(row.get("title", ""))


def verify_photo(rgb, parser):
    thumbnail = rgb[::3, ::3]
    saturation = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2HSV)[..., 1]
    median_sat = float(np.median(saturation) / 255.)
    flat = thumbnail.reshape(-1, 3).astype(np.float32)
    if min(flat.std(0)) < 1e-4:
        correlation = 1.
    else:
        coefficients = np.corrcoef(flat, rowvar=False)
        correlation = float(coefficients[np.triu_indices(3, 1)].mean())
    metrics = {"median_saturation": median_sat, "rgb_correlation": correlation}
    if median_sat < .07 or correlation > .992:
        return None, metrics, "monochrome_or_sepia"
    parse = parser(rgb)
    shape = rgb.shape[1], rgb.shape[0]
    skin = cv2.resize(parse[2] + parse[3], shape, interpolation=cv2.INTER_LINEAR) >= .55
    skin_fraction = float(skin.mean())
    metrics["parsed_skin_fraction"] = skin_fraction
    if skin_fraction < .025:
        return None, metrics, "insufficient_visible_skin"
    _, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
    natural = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    ratio = float(natural[skin].mean())
    metrics["human_skin_chrominance_fraction"] = ratio
    if ratio < .55:
        return None, metrics, "unnatural_skin_chrominance"
    return parse, metrics, None


def authentic_bulk(points, parse, title):
    h, w = parse.shape[-2:]
    pixels = points[:, :2] * (w, h)
    shoulders = pixels[11:13]
    span = np.linalg.norm(shoulders[0] - shoulders[1])
    if OUTERWEAR.search(title):
        return True
    for elbow, wrist in ((13, 15), (14, 16)):
        if (points[[elbow, wrist], 3].max() >= .48
                and np.any((pixels[[elbow, wrist], 1] < shoulders[:, 1].mean() + .12 * span)
                           & (points[[elbow, wrist], 3] >= .48))):
            return True
        if points[[elbow, wrist], 3].min() >= .42:
            region = np.zeros((h, w), np.uint8)
            start = pixels[elbow]
            midpoint = .3 * start + .7 * pixels[wrist]
            cv2.line(region, tuple(np.rint(start).astype(int)), tuple(np.rint(midpoint).astype(int)), 1,
                     max(3, round(span * .12)))
            mask = region.astype(bool)
            if mask.any() and float((parse[4][mask] > .52).mean()) >= .50:
                return True
    return False


def prepare(root, archive, smoke_pool):
    cv2.setNumThreads(1)
    manifest = archive / MANIFEST
    existing = read_lines(manifest)
    done = {r["sample_id"] for r in existing}
    used = {r["parent_sha256"] for r in existing}
    groups = {r["job_id"]: r["split"] for r in existing}
    counts = Counter((r["split"], r["category_v51"]) for r in existing)
    limits = {"train": {"desk": 680, "bulk": 620, "flow": 355}, "val": {"desk": 50, "bulk": 55, "flow": 48}}
    if smoke_pool:
        limits = {"val": {k: smoke_pool for k in ("desk", "bulk", "flow")}}
    source_hashes, source_phashes = set(), set()
    for folder in (root / "datasets/blind_test_6", root / "v40/evaluations/live_closeup_gate"):
        for path in folder.iterdir():
            if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                source_hashes.add(sha256(path))
                with Image.open(path) as image:
                    source_phashes.add(phash(np.asarray(image.convert("RGB"))))
    source_hashes.update(r["input_sha256"] for r in read_lines(root / "v20/datasets/flow_source_pool.jsonl")
                         if r["split"] == "blind_video_test")
    parser, detector = SemanticParser(), PoseReader()
    rejected = Counter()
    for row, path, pose_path in source_crops(root):
        sample, split = row["sample_id"], row["split"]
        if not source_allowed(row):
            rejected["source_metadata_or_blacklist"] += 1
            continue
        if split not in limits or sample in done or groups.get(row["job_id"], split) != split:
            continue
        flow = row["source_kind"] == "flow_photoreal"
        if all(counts[split, k] >= limits[split][k] for k in (("flow",) if flow else ("desk", "bulk"))):
            continue
        parent = sha256(path)
        if parent != row["input_sha256"] or parent in source_hashes | used:
            rejected["checksum_or_holdout"] += 1
            continue
        with Image.open(path) as image:
            bounds = original_bounds(row, image.size)
            photo = np.asarray(image.convert("RGB"))
        fingerprint = phash(photo)
        if any((fingerprint ^ reference).bit_count() <= 5 for reference in source_phashes):
            rejected["holdout_near_duplicate"] += 1
            continue
        points = detector(photo) if pose_path is None else np.load(pose_path, allow_pickle=False)
        if points is None or points[11:13, 3].min() < .35:
            rejected["shoulder_visibility"] += 1
            continue
        seed = int(parent[:16], 16) % (2**63 - 1)
        for category in (("flow",) if flow else ("bulk", "desk")):
            if counts[split, category] >= limits[split][category]:
                continue
            crop = fit_webcam(photo, points, bounds, category, random.Random(seed),
                              max_shoulder_y=.55 if flow else .63)
            if crop is None:
                rejected["native_crop"] += 1
                continue
            active, landmarks, window = crop
            parse, stats, reason = verify_photo(active, parser)
            if reason:
                rejected[reason] += 1
                continue
            if category == "bulk" and not authentic_bulk(landmarks, parse, row.get("title", "")):
                rejected["no_authentic_outerwear_or_raised_arm"] += 1
                continue
            framed, box = fit_canvas(active, FAST, border=cv2.BORDER_REPLICATE)
            folder = archive / "datasets/inputs" / sample
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(active).save(folder / "active_rgb.png")
            Image.fromarray(framed).save(folder / "person.png")
            np.save(folder / "pose_active.npy", landmarks)
            append_record(manifest, {**row, "pair": folder.relative_to(archive).as_posix(), "person_name": "person.png",
                                     "category_v51": category, "parent_sha256": parent, "source_crop": window,
                                     "input_sha256": sha256(folder / "person.png"), "active_sha256": sha256(folder / "active_rgb.png"),
                                     "active_box": box, "skin_qc": stats, "seed": seed})
            done.add(sample)
            used.add(parent)
            groups[row["job_id"]] = split
            counts[split, category] += 1
            break
        if all(counts[split, label] >= cap for split, caps in limits.items() for label, cap in caps.items()):
            break
    write_json(archive / "datasets/source_summary.json", {"counts": {f"{s}/{k}": n for (s, k), n in counts.items()},
               "rejected": dict(rejected), "held_out_flow_frames": 96, "synthetic_clothing_overlays": 0})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts_archive"))
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v51"))
    p.add_argument("--smoke-pool", type=int, default=0, help="Only stage this many validation candidates in each category")
    args = p.parse_args()
    prepare(args.root, args.archive, args.smoke_pool)
