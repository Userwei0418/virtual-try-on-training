"""Verify garment library provenance and prepare a visual quality review."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from training.archive import read_lines, sha256, write_json
from training.garments_v60 import CATALOG, LIBRARY, PHASH_RADIUS, fingerprint


def inspect_garment(image):
    rgba = np.asarray(image)
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    solid = alpha >= 128
    if not solid.any():
        return ["empty_alpha"], {}
    height, width = solid.shape
    x, y, w, h = cv2.boundingRect(solid.astype(np.uint8))
    _, _, components, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8), connectivity=8)
    component_remainder = 1. - components[1:, cv2.CC_STAT_AREA].max() / solid.sum()
    edge = max(1, round(.02 * min(height, width)))
    band = np.ones_like(solid)
    band[edge:-edge, edge:-edge] = False
    corner = np.zeros_like(solid)
    corner[:edge, :edge] = corner[:edge, -edge:] = corner[-edge:, :edge] = corner[-edge:, -edge:] = True
    boundary_fraction = float(solid[band].mean())
    corners_dark = float(((rgb.max(axis=2) < 45) & solid)[corner].mean())
    occupancy = float(solid.sum() / (w * h))
    reasons = []
    if component_remainder > .035:
        reasons.append("disconnected_alpha")
    if min(x, y, width - x - w, height - y - h) <= 1 or boundary_fraction > .05:
        reasons.append("clipped_alpha")
    if corners_dark > .05:
        reasons.append("opaque_dark_corners")
    if occupancy > .92 or min(w, h) / max(w, h) < .31:
        reasons.append("inspect_unusual_silhouette")
    return reasons, {"opaque_fraction": float(solid.mean()), "solid_bbox_fill": occupancy,
                     "disconnected_fraction": float(component_remainder), "boundary_fraction": boundary_fraction,
                     "opaque_dark_corner_fraction": corners_dark, "silhouette_bbox_xywh": [x, y, w, h]}


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = sorted(read_lines(root / CATALOG), key=lambda row: (row["category"], row["split"], row["garment_id"]))
    records, gallery = [], []
    policy = Counter()
    for number, row in enumerate(rows):
        image_path, mask_path = root / row["path"], root / row["alpha_mask"]
        if sha256(image_path) != row["sha256"] or sha256(mask_path) != row["alpha_sha256"]:
            raise ValueError(f"Garment hash mismatch {row['garment_id']}")
        with Image.open(image_path) as photo, Image.open(mask_path) as mask:
            image = photo.convert("RGBA")
            if fingerprint(image) != row["phash"] or not np.array_equal(mask.convert("L"), image.getchannel("A")):
                raise ValueError(f"Garment mask or perceptual hash mismatch {row['garment_id']}")
        reasons, metrics = inspect_garment(image)
        policy[row["license"]] += 1
        records.append({"index": number, "garment_id": row["garment_id"], "split": row["split"],
                        "category": row["category"], "source": row["source"], "license": row["license"],
                        "manual_review_reasons": reasons, **metrics})
        tile = Image.new("RGB", (134, 124), "#d7dade")
        thumb = ImageOps.contain(image, (128, 118), Image.Resampling.LANCZOS)
        tile.paste(thumb, ((134-thumb.width)//2, (124-thumb.height)//2), thumb.getchannel("A"))
        gallery.append(tile)
    train = [row for row in rows if row["split"] == "train"]
    held = [row for row in rows if row["split"] == "heldout"]
    if any((int(a["phash"], 16) ^ int(b["phash"], 16)).bit_count() <= PHASH_RADIUS for a in train for b in held):
        raise ValueError("Cross-split garment perceptual duplicate")
    for first in range(0, len(records), 56):
        page = Image.new("RGB", (8 * 142, 7 * 151), "#181b21")
        draw = ImageDraw.Draw(page)
        for offset, (record, item) in enumerate(zip(records[first:first+56], gallery[first:first+56], strict=True)):
            x, y = offset % 8 * 142, offset // 8 * 151
            page.paste(item, (x+4, y+4))
            highlight = "#ffa263" if record["manual_review_reasons"] else "white"
            draw.text((x+4, y+130), f'{record["index"]:03d} {record["category"]}', fill=highlight)
        page.save(output / f"library-{first//56:02d}.jpg", quality=89)
    report = {"count": len(rows), "splits": dict(Counter(row["split"] for row in rows)),
              "licenses": dict(policy), "alpha_and_hash_errors": 0, "cross_split_phash_conflicts": 0,
              "flagged_for_visual_review": sum(bool(row["manual_review_reasons"]) for row in records), "records": records}
    write_json(output / "library-audit.json", report)
    print({k: v for k, v in report.items() if k != "records"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LIBRARY)
    parser.add_argument("--output", type=Path, default=Path("artifacts_archive/v60/evaluations/garment-library-review"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.root, args.output)
