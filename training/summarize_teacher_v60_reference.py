"""Combine native reference results only after every render and visual review exists."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from training.archive import sha256, write_json
from training.evaluate_teacher_v60_reference import CONTROLS, PRIMARY, VARIANTS


PARTS = ("neckline", "sleeve", "silhouette", "print", "old_clothing_residue", "face_change", "body_change")
STAGES = ("raw", "composite")
RATINGS = {"pass", "partial", "fail", "not_visible", "not_applicable"}


def agreement(first, second):
    with Image.open(first) as source, Image.open(second) as other:
        a, b = (np.asarray(img.convert("RGB")) for img in (source, other))
    mse = np.square(a.astype(np.float32)-b).mean()
    return {"psnr_db": float(10*np.log10(255**2/max(1e-5, mse))),
            "ssim": float(structural_similarity(a, b, channel_axis=-1, data_range=255))}


def review_scores(review, cohort):
    report = {}
    for stage in STAGES:
        rows = [review[str(index)][stage] for index in cohort]
        report[stage] = {"structure_correct": sum(item["neckline"] == item["sleeve"] == "pass" for item in rows),
                         "both_parts_visible": sum(all(item[part] not in {"not_visible", "not_applicable"}
                                                       for part in ("neckline", "sleeve")) for item in rows),
                         "parts": {part: dict(Counter(item[part] for item in rows)) for part in PARTS}}
    return report


def run(args):
    expected = {str(index) for index in PRIMARY + CONTROLS}
    reviews = json.loads(args.review.read_text())
    records = {}
    for variant in VARIANTS:
        if set(reviews.get(variant, {})) != expected:
            raise ValueError(f"Review all 20 pairs for {variant}")
        for index in PRIMARY + CONTROLS:
            folder = args.root / f"case-{index:02d}"
            record = json.loads((folder / f"{variant}.json").read_text())
            for stage in STAGES:
                if sha256(folder / f"{variant}-{stage}.png") != record[f"{stage}_sha256"]:
                    raise ValueError(f"Invalid saved image hash in {variant} case {index}")
                labels = reviews[variant][str(index)][stage]
                if any(labels.get(part) not in RATINGS for part in PARTS):
                    raise ValueError(f"Missing visual label in {variant} case {index}, {stage}")
            if variant != "R1":
                first = records["R1", index]
                keys = ("seed", "input_sha256", "garment_sha256", "roi_ltrb", "canvas_hw")
                if any(first[k] != record[k] for k in keys):
                    raise ValueError(f"Mismatched comparison input in {variant} case {index}")
                if first["starting_noise_sha256"] != record["starting_noise_sha256"]:
                    raise ValueError(f"Starting noise changed from R1 to {variant} on case {index}")
            records[variant, index] = record
    modes = {}
    for variant in VARIANTS:
        rows = [records[variant, index] for index in PRIMARY + CONTROLS]
        raw_bg, composite_bg = ([row["qc"][key] for row in rows if row["qc"][key] is not None]
                                for key in ("raw_background_psnr_db", "background_psnr_db"))
        modes[variant] = {"rendered": len(rows), "primary_16": review_scores(reviews[variant], PRIMARY),
                          "additional_controls_4": review_scores(reviews[variant], CONTROLS),
                          "median_seconds": median(row["total_seconds"] for row in rows),
                          "median_model_and_preprocess_seconds": median(row["model_and_upstream_preprocess_seconds"] for row in rows),
                          "first_case_seconds": rows[0]["total_seconds"], "dtype": sorted({row["dtype"] for row in rows}),
                          "device": sorted({row["device"] for row in rows}),
                          "median_raw_background_psnr_db": median(raw_bg) if raw_bg else None,
                          "median_composite_background_psnr_db": median(composite_bg) if composite_bg else None,
                          "raw_background_35_db": sum(value >= 35 for value in raw_bg),
                          "composite_face_touched": sum(row["qc"]["face_alpha"] > 0 for row in rows)}
    parity = []
    for index in PRIMARY + CONTROLS:
        folder = args.root / f"case-{index:02d}"
        parity.append({"case": index, **agreement(folder / "R1-raw-roi.png", folder / "R5-raw-roi.png"),
                       "structure_agrees_raw": all(reviews["R1"][str(index)]["raw"][key] == reviews["R5"][str(index)]["raw"][key]
                                                   for key in ("neckline", "sleeve"))})
    write_json(args.root / "summary.json", {"rendered_images": len(records), "variants": modes,
        "R1_R5_native_same_start_noise": {"cases": parity, "median_raw_psnr_db": median(row["psnr_db"] for row in parity),
                                           "median_raw_ssim": median(row["ssim"] for row in parity),
                                           "structure_agrees_raw_pairs": sum(row["structure_agrees_raw"] for row in parity)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts_archive/v60/evaluations/teacher-native-reference"))
    parser.add_argument("--review", type=Path, required=True)
    run(parser.parse_args())
