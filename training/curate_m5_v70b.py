"""Stage source-group-isolated tops from the approved V6 training library."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from engine.livemirror_engine import in_frame_landmarks, sized_maps
from training.agnostic_v52 import crop_points
from training.archive import read_lines, sha256, write_json
from training.curate_m5_v60 import FRAMING_HAZARDS, garment_pool, person_pool
from training.garments_v60 import active_catalog
from training.resume_v60_inputs import make_plan, people_split, write_jsonl


RECLAIM = Path("artifacts_archive/v60/m5-tops-reclaim-20261209")
DEV = Path("artifacts_archive/v60/evaluations/hybrid-dev18")
LIBRARY = Path("data/garments_v60")
QUOTAS = {
    "tshirt": 25, "polo": 20, "tank_top": 14, "shirt_blouse": 16,
    "long_sleeve_tee": 13, "knitwear": 12, "hoodie_sweatshirt": 11, "jacket_coat": 9,
}
SHORT_TARGETS = {"tshirt", "polo", "tank_top"}


def clothing_evidence(item, parser):
    _, _, parent, pose, _, _, bounds, _ = item
    with Image.open(parent) as image:
        points = crop_points(np.load(pose, allow_pickle=False), bounds, *image.size)
        crop = image.crop(bounds).convert("RGB")
        crop.thumbnail((360, 360), Image.Resampling.BILINEAR)
        rgb = np.asarray(crop)
    height, width = rgb.shape[:2]
    visible = in_frame_landmarks(points)
    xy = points[:, :2] * (width - 1, height - 1)
    shoulders = xy[11:13]
    cx, sy = shoulders.mean(axis=0)
    span = np.linalg.norm(shoulders[0] - shoulders[1])
    masks = sized_maps(parser(rgb), (width, height))
    sleeves = []
    for elbow, wrist in ((13, 15), (14, 16)):
        if visible[[elbow, wrist]].all():
            probes = xy[elbow] + np.linspace(.24, .80, 7)[:, None] * (xy[wrist] - xy[elbow])
            x, y = np.rint(probes).astype(int).T
            sleeves.append(float(masks[y, x, 4].mean()))
    y, x = np.ogrid[:height, :width]
    neck = (np.abs(x - cx) <= .27 * span) & (y >= sy - .34 * span) & (y <= sy - .11 * span)
    collar = float(((masks[..., 4] + .65 * masks[..., 5])[neck]).mean()) if neck.any() else 0.
    return max(sleeves, default=0.), collar


def curate(output):
    root = Path.cwd()
    validated = read_lines(RECLAIM / "accepted.jsonl")
    catalog = active_catalog(LIBRARY)
    people = people_split(root)
    known = read_lines(Path("artifacts_archive/v60/datasets/teacher-plan.jsonl"))
    _, reserved = make_plan(known, people, catalog)
    evaluation_garments = {json.loads((DEV / f"dev-{i:02d}" / "inputs.json").read_text())["garment_id"]
                           for i in range(1, 19)}
    reserved = set(reserved) | evaluation_garments
    garments = garment_pool(LIBRARY, catalog, reserved)
    portraits = [item for item in person_pool(root, people) if not FRAMING_HAZARDS.search(item[0].get("title", ""))]
    used_groups = {row["job_id"] for row in validated}
    used_parents = {row["parent_sha256"] for row in validated}
    used_hashes = [int(row["active_phash"], 16) for row in validated]
    used_garments = {row["garment_id"] for row in validated}
    from training.real_sources_v31 import SemanticParser

    cv2.setNumThreads(1)
    parser = SemanticParser()
    source_evidence = {}
    screened = sorted(portraits, key=lambda item: (not item[5], item[7]))[:280]
    for item in screened:
        try:
            source_evidence[item[0]["sample_id"]] = clothing_evidence(item, parser)
        except (ValueError, OSError, cv2.error):
            continue
    # Interleave styles so a deadline never leaves a single-category prefix.
    stages = [
        (category, i) for i in range(max(QUOTAS.values()))
        for category, quota in QUOTAS.items() if i < quota
    ]
    candidates = []
    for category, index in stages:
        available = [cloth for cloth in garments[category] if cloth["garment_id"] not in used_garments]
        if not available:
            continue
        # The original pool orders deliberate prints/textures before plain garments.
        cloth = available[0]
        def source_order(item):
            row, _, _, _, _, outerwear, _, risk = item
            # Include ordinary short-sleeve portraits among harder clothing changes.
            prefer_outerwear = category in SHORT_TARGETS and index % 3 != 2
            sleeve, collar = source_evidence.get(row["sample_id"], (0., 0.))
            weight = max(sleeve, .85 * collar, .55 if outerwear else 0.)
            return (risk - .58 * weight if prefer_outerwear else risk, row["sample_id"])

        for person in sorted(portraits, key=source_order):
            row, crop, parent, pose, framing, outerwear, bounds, risk = person
            phash = int(row["active_phash"], 16)
            if (row["job_id"] in used_groups or row["parent_sha256"] in used_parents
                    or any((phash ^ other).bit_count() <= 8 for other in used_hashes)):
                continue
            if not parent.is_file() or not pose.is_file() or sha256(parent) != row["parent_sha256"]:
                continue
            pair = digest(f'v70b:{row["sample_id"]}:{cloth["garment_id"]}'.encode()).hexdigest()
            sleeve, collar = source_evidence.get(row["sample_id"], (0., 0.))
            candidates.append({
                **row, "name": f"v70b-{len(candidates)+1:03d}", "person_id": row["sample_id"],
                "sample_id": pair, "seed": int(pair[:16], 16) % (2**63-1), "wider_framing": framing,
                "outerwear_title": outerwear, "pose_context_risk": risk, "crop_path": str(crop.relative_to(root)),
                "parent_path": str(parent.relative_to(root)), "parent_content_ltrb": bounds, "pose_sha256": sha256(pose),
                "garment_id": cloth["garment_id"], "garment_path": cloth["path"], "garment_category": category,
                "garment_sha256": cloth["sha256"], "garment_phash": cloth["phash"], "garment_license": cloth["license"],
                "garment_license_url": cloth["license_url"], "garment_source": cloth["source"],
                "detail_score": cloth["detail_score"], "explicit_print": cloth["explicit_print"],
                "source_forearm_clothes": sleeve, "source_high_collar": collar,
            })
            used_groups.add(row["job_id"])
            used_parents.add(row["parent_sha256"])
            used_hashes.append(phash)
            used_garments.add(cloth["garment_id"])
            break
    if len(candidates) < 90:
        raise ValueError(f"Only {len(candidates)} isolated training candidates")
    write_jsonl(output / "candidates.jsonl", candidates)
    write_json(output / "candidate-summary.json", {
        "count": len(candidates), "training_catalog_size": sum(row["split"] == "train" and row["garment_id"] not in reserved
                                                               for row in catalog),
        "by_category": dict(Counter(row["garment_category"] for row in candidates)),
        "unique_source_groups": len({row["job_id"] for row in candidates}),
        "outerwear_title_matches": sum(row["outerwear_title"] for row in candidates),
        "source_forearm_or_collar_challenges": sum(row["garment_category"] in SHORT_TARGETS and (
            row["source_forearm_clothes"] >= .45 or row["source_high_collar"] >= .35) for row in candidates),
        "explicit_print_matches": sum(row["explicit_print"] for row in candidates),
        "known_development_ids_excluded": len(evaluation_garments),
        "heldout_metadata_excluded": sum(row["split"] == "heldout" for row in catalog),
        "candidates_sha256": sha256(output / "candidates.jsonl"),
    })
    print(f"Staged {len(candidates)} independent training candidates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    curate(parser.parse_args().output)
