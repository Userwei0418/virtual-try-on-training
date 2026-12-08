"""Select licensed, wider training fixtures without opening the held-out garments."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256 as digest
from pathlib import Path
from random import Random
import re

import cv2
import numpy as np
from PIL import Image

from engine.livemirror_engine import body_context, in_frame_landmarks
from training.archive import read_lines, sha256, write_json
from training.evaluate_agnostic_v52 import crop_points
from training.garments_v60 import active_catalog
from training.prepare_webcam_v50 import PHOTOGRAPH_LICENSES, original_bounds, source_crops
from training.resume_v60_inputs import make_plan, people_split, write_jsonl


QUOTAS = {"tshirt": 18, "long_sleeve_tee": 10, "shirt_blouse": 16, "polo": 15, "hoodie_sweatshirt": 13,
          "knitwear": 9, "jacket_coat": 10, "tank_top": 16, "dress_upper": 13}
GARMENT_LICENSES = {"CC0-1.0", "Project-generated output under OpenAI Terms of Use"}
PRINT = re.compile(r"graphic|print|text|plaid|stripe|logo|letter|checkered|check pattern", re.I)
OUTERWEAR = re.compile(r"coat|jacket|hoodie|sweater|blazer|fleece|parka|long.sleev", re.I)
# Garments visually checked in the 120-pair preview. Unlisted pieces include
# one-pieces, cap sleeves, lingerie, back views and redundant styles.
OVERNIGHT_TOPS = {
    "tank_top": (2, 4, 5, 6, 7, 8, 10, 12, 14, 15, 16),
    "tshirt": (30, 31, 32, 33, 34, 35, 36, 37, 41, 42, 43, 44, 46, 47),
    "long_sleeve_tee": (48, 50, 51, 52, 53, 54, 55, 56, 57),
    "shirt_blouse": (58, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 72, 73),
    "polo": (74, 75, 76, 77, 79, 81, 82, 83, 86, 87, 88),
    "hoodie_sweatshirt": (89, 90, 91, 92, 95, 97, 98, 99, 100, 101),
    "knitwear": (102, 103, 104, 105, 106, 107, 109, 110),
    "jacket_coat": (112, 113, 115, 116, 117, 118, 119, 120),
}
VISIBLE_PORTRAITS = {2, 4, 7, 8, 12, 16, 37, 40, 43, 46, 48, 52, 53, 58, 59, 67, 73, 75,
                     87, 88, 92, 95, 96, 99, 100, 101, 104, 109, 112, 113, 115, 118}
FRAMING_HAZARDS = re.compile(
    r"podium|lectern|speeches|keynote|conference|interview|concert|recital|performance|doll|figure|mannequin|"
    r"guitar|violin|wrestl|fishing|cycl|marathon|race|trophy|balloons|costume|selfie|mirror|statue", re.I)
AUDITED_STAGING_SHA256 = "3205c4367260c00ab03c2be08ba3062062205059521fbc3f6a7c3437705c2894"


def textile_detail(path):
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA").resize((112, 112), Image.Resampling.LANCZOS))
    core = cv2.erode((rgba[..., 3] >= 240).astype(np.uint8), np.ones((13, 13), np.uint8)) != 0
    if core.sum() < 25:
        return 0.
    gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    edge = np.abs(gray-cv2.GaussianBlur(gray, (0, 0), 1.8))
    return float(np.quantile(edge[core], .80))


def garment_pool(root, catalog, reserved):
    buckets = defaultdict(list)
    sealed = [row for row in catalog if row["split"] == "heldout" or row["garment_id"] in reserved]
    banned = {item[key] for item in sealed for key in ("sha256", "source_sha256")}
    near = [int(row["phash"], 16) for row in sealed]
    for row in catalog:
        if (row["split"] != "train" or row["license"] not in GARMENT_LICENSES or row["garment_id"] in reserved
                or {row["sha256"], row["source_sha256"]} & banned
                or any((int(row["phash"], 16) ^ other).bit_count() <= 5 for other in near)):
            continue
        path = root / row["path"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Garment changed: {row['garment_id']}")
        emphasis = bool(PRINT.search(row["source"]))
        detail = textile_detail(path) if row["category"] in ("tshirt", "shirt_blouse", "polo", "long_sleeve_tee") else 0.
        buckets[row["category"]].append({**row, "detail_score": detail, "explicit_print": emphasis})
    for rows in buckets.values():
        rows.sort(key=lambda row: (-row["explicit_print"], -row["detail_score"], row["garment_id"]))
    return buckets


def person_pool(root, people):
    validation = [row for row, _ in people if row["v60_role"] != "train"]
    jobs = {row["job_id"] for row in validation}
    parents = {row["parent_sha256"] for row in validation}
    hashes = [int(row["active_phash"], 16) for row in validation]
    train = {row["sample_id"]: (row, archive) for row, archive in people if row["v60_role"] == "train"}
    pool = []
    for source, parent, pose in source_crops(root / "artifacts_archive"):
        if (source["sample_id"] not in train or pose is None or source["source_kind"] != "licensed_photo"
                or source["license"] not in PHOTOGRAPH_LICENSES or not source.get("license_url")):
            continue
        row, archive = train[source["sample_id"]]
        if (row["job_id"] in jobs or row["parent_sha256"] in parents
                or any((int(row["active_phash"], 16) ^ other).bit_count() <= 8 for other in hashes)):
            continue
        with Image.open(parent) as image:
            width, height = image.size
        bounds = original_bounds(source, (width, height))
        points = crop_points(np.load(pose, allow_pickle=False), bounds, width, height)
        content_width, content_height = bounds[2]-bounds[0], bounds[3]-bounds[1]
        context = body_context(points, content_width, content_height)
        landmarks = in_frame_landmarks(points)
        span = context["shoulder_span_px"]
        if (not context["half_body_supported"] or not landmarks[:11].any() or not landmarks[13:15].all()
                or context["below_shoulder_spans"] < 1.22 or not .20 <= span/content_width <= .70):
            continue
        crop = archive / row["pair"] / "person.png"
        if crop.is_file():
            xy = points[:, :2] * (content_width, content_height)
            center = xy[11:13].mean(axis=0)
            hands_over_neck = (landmarks[15:17] & (np.abs(xy[15:17, 0]-center[0]) <= .43*span)
                               & (xy[15:17, 1] <= center[1]+.35*span)).any()
            frontal = (abs(xy[0, 0]-center[0])/span + .6*abs(xy[11, 1]-xy[12, 1])/span
                       + .5*hands_over_neck + .35*(not landmarks[0]))
            pool.append((row, crop, parent, pose, context, bool(OUTERWEAR.search(source["title"])), bounds, float(frontal)))
    return pool


def curate(root, output):
    people = people_split(root)
    catalog = active_catalog(root / "data/garments_v60")
    plan = read_lines(root / "artifacts_archive/v60/datasets/teacher-plan.jsonl")
    _, development = make_plan(plan, people, catalog)
    garments = garment_pool(root / "data/garments_v60", catalog, development)
    portraits = person_pool(root, people)
    Random(606532).shuffle(portraits)
    front = sorted(portraits, key=lambda item: item[7])
    outerwear = sorted(front, key=lambda item: not item[5])
    rows, used_people, used_garments, person_hashes = [], set(), set(), []
    jobs = Counter()
    for category, quota in sorted(QUOTAS.items(), key=lambda item: item[0] not in ("tank_top", "dress_upper")):
        available = garments[category]
        if not available:
            raise ValueError(f"No isolated garments in {category}")
        for n in range(quota):
            cloth = available[n % len(available)]
            clothing_hash = int(cloth["phash"], 16)
            if n < len(available):
                used_garments.add(cloth["garment_id"])
            options = portraits if n % 5 == 4 else front
            if category in ("tank_top", "dress_upper") and n < 8:
                options = outerwear
            person = next((item for item in options if item[0]["parent_sha256"] not in used_people
                           and jobs[item[0]["job_id"]] < 3
                           and all((int(item[0]["active_phash"], 16) ^ other).bit_count() > 8 for other in person_hashes)), None)
            if person is None:
                raise ValueError(f"Insufficient independent wider portraits at {len(rows)}")
            row, crop, parent, pose, framing, wears_outerwear, bounds, pose_risk = person
            if sha256(parent) != row["parent_sha256"] or sha256(crop) != row["input_sha256"]:
                raise ValueError(f"Portrait changed: {row['sample_id']}")
            used_people.add(row["parent_sha256"])
            person_hashes.append(int(row["active_phash"], 16))
            jobs[row["job_id"]] += 1
            pair = digest(f'{row["sample_id"]}:{cloth["garment_id"]}'.encode()).hexdigest()
            rows.append({**row, "name": f"train-{len(rows)+1:03d}", "person_id": row["sample_id"], "sample_id": pair,
                         "seed": int(pair[:16], 16) % (2**63-1), "wider_framing": framing, "outerwear_title": wears_outerwear,
                         "pose_context_risk": pose_risk,
                         "crop_path": str(crop.relative_to(root)), "parent_path": str(parent.relative_to(root)), "parent_content_ltrb": bounds,
                         "pose_sha256": sha256(pose), "garment_id": cloth["garment_id"], "garment_path": cloth["path"],
                         "garment_category": category, "garment_sha256": cloth["sha256"], "garment_phash": f"{clothing_hash:016x}",
                         "garment_license": cloth["license"], "garment_license_url": cloth["license_url"],
                         "garment_source": cloth["source"], "detail_score": cloth["detail_score"]})
    write_jsonl(output / "candidates.jsonl", rows)
    write_json(output / "candidate-summary.json", {"count": len(rows), "by_category": dict(QUOTAS), "people": len(used_people),
        "source_groups": len(jobs), "usable_wider_portraits": len(portraits), "distinct_garments": len(used_garments),
        "available_by_category": {category: len(items) for category, items in sorted(garments.items())},
        "development_excluded": len(development), "sealed_heldout_excluded": sum(row["split"] == "heldout" for row in catalog),
        "candidates_sha256": sha256(output / "candidates.jsonl"), "labeling_started": False})


def overnight(root, staged, output, exclude_portraits):
    """Select vetted tops and replace obscured people from the same training-only pool."""
    manifest = staged / "candidates.jsonl"
    if sha256(manifest) != AUDITED_STAGING_SHA256:
        raise ValueError("The per-garment visual decisions apply only to the verified staging manifest")
    existing = {int(row["name"].split("-")[-1]): row for row in read_lines(manifest)}
    if len(existing) != 120:
        raise ValueError("The 84-pair selection is defined against the audited 120-pair manifest")
    people = people_split(root)
    plan = read_lines(root / "artifacts_archive/v60/datasets/teacher-plan.jsonl")
    catalog = active_catalog(root / "data/garments_v60")
    _, development = make_plan(plan, people, catalog)
    allowed = {row["garment_id"] for group in garment_pool(root / "data/garments_v60", catalog, development).values()
               for row in group}
    pool = person_pool(root, people)
    visible_ids = {existing[i]["person_id"] for i in VISIBLE_PORTRAITS}
    serious = set(exclude_portraits)
    pool = [item for item in pool if item[0]["sample_id"] not in serious
            and not FRAMING_HAZARDS.search(item[0].get("title", ""))]
    candidates, used, hashes = [], set(), []
    jobs = Counter()
    for index in range(max(map(len, OVERNIGHT_TOPS.values()))):
        for category, selection in OVERNIGHT_TOPS.items():
            if index >= len(selection):
                continue
            old = existing[selection[index]]
            if old["garment_category"] != category or old["garment_id"] not in allowed:
                raise ValueError(f"Staged garment outside its verified split: {old['name']}")
            options = sorted(pool, key=lambda item: (
                item[0]["sample_id"] not in visible_ids,
                category == "tank_top" and item[5] and index >= 4,
                item[7] + .12*jobs[item[0]["job_id"]],
                item[0]["sample_id"]))
            person = next(item for item in options if item[0]["parent_sha256"] not in used and jobs[item[0]["job_id"]] < 2
                          and all((int(item[0]["active_phash"], 16) ^ other).bit_count() > 8 for other in hashes))
            row, crop, parent, pose, framing, wears_outerwear, bounds, pose_risk = person
            if sha256(parent) != row["parent_sha256"] or sha256(crop) != row["input_sha256"]:
                raise ValueError(f"Portrait checksum mismatch: {row['sample_id']}")
            garment = {key: value for key, value in old.items() if key.startswith("garment_") or key == "detail_score"}
            identifier = digest(f"{row['sample_id']}:{old['garment_id']}".encode()).hexdigest()
            candidates.append({**row, **garment, "name": f"train-{len(candidates)+1:03d}", "staged_garment_name": old["name"],
                "person_id": row["sample_id"], "sample_id": identifier, "seed": int(identifier[:16], 16) % (2**63-1),
                "wider_framing": framing, "outerwear_title": wears_outerwear, "pose_context_risk": pose_risk,
                "sleeveless_target": category == "tank_top" or selection[index] == 113,
                "crop_path": str(crop.relative_to(root)), "parent_path": str(parent.relative_to(root)),
                "parent_content_ltrb": bounds, "pose_sha256": sha256(pose)})
            used.add(row["parent_sha256"])
            hashes.append(int(row["active_phash"], 16))
            jobs[row["job_id"]] += 1
    write_jsonl(output / "candidates.jsonl", candidates)
    write_json(output / "candidate-summary.json", {"count": len(candidates), "by_category": dict(Counter(
        row["garment_category"] for row in candidates)), "person_source_groups": len(jobs), "wider_portraits": len(pool),
        "excluded_portraits": sorted(serious), "development_excluded": len(development),
        "sealed_heldout_excluded": sum(row["split"] == "heldout" for row in catalog),
        "staged_manifest_sha256": sha256(staged / "candidates.jsonl"),
        "candidates_sha256": sha256(output / "candidates.jsonl")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--from-staged", type=Path)
    cli.add_argument("--exclude-portraits", type=Path)
    args = cli.parse_args()
    if args.from_staged:
        exclusions = args.exclude_portraits.read_text().splitlines() if args.exclude_portraits else []
        overnight(Path.cwd(), args.from_staged, args.output, exclusions)
    else:
        curate(Path.cwd(), args.output)
