"""Verify and summarize the completed local Teacher matrix and factor checks."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from training.archive import sha256, write_json


def load_records(folder, variant, expected):
    path = folder / f"{variant}-metrics.json"
    payload = json.loads(path.read_text())
    if payload["completed"] != expected or len(payload["cases"]) != expected:
        raise ValueError(f"Expected {expected} completed renders for variant {variant}")
    rows = {row["case"]: row for row in payload["cases"]}
    if len(rows) != expected:
        raise ValueError("Duplicate cases in ablation result")
    for index, row in rows.items():
        if row["canvas_hw"] != [576, 384] or row["variant"] != variant:
            raise ValueError("Ablation runtime or canvas changed within a mode")
        if row["raw_sha256"] != sha256(folder / f"case-{index:02d}" / f"{variant}-raw.png"):
            raise ValueError(f"Raw result changed for case {index:02d} {variant}")
    return rows


def same_case(a, b):
    return all(a[key] == b[key] for key in ("sample_id", "seed", "garment_sha256", "input_sha256", "canvas_hw"))


def summarize(root):
    main = root / "teacher-ablation"
    visual = json.loads((main / "visual-review.json").read_text())
    if not visual.get("complete") or visual.get("reviewed_cases") != 16:
        raise ValueError("Review all 16 pairs visually before summarizing")
    metrics = {mode: load_records(main, mode, 16) for mode in "ABCD"}
    baseline = metrics["A"]
    if set(visual["cases"]) != {f"{index:02d}" for index in baseline}:
        raise ValueError("Visual review and numerical cases disagree")
    variants = {}
    for mode, rows in metrics.items():
        if rows.keys() != baseline.keys() or any(not same_case(baseline[index], row) for index, row in rows.items()):
            raise ValueError("Person/garment/seed changed within the ablation")
        reasons = Counter(reason for row in rows.values() for reason in row["rejections"])
        visual_checks = [visual["cases"][f"{index:02d}"][mode] for index in rows]
        variants[mode] = {"cases": len(rows), "numeric_prechecks_passed": sum(not row["rejections"] for row in rows.values()),
                          "black_spill_cases": reasons["black_padding_spill"], "background_below_35_db": reasons["raw_background_psnr_db"],
                          "nonzero_face_alpha_cases": sum(row["qc"]["face_alpha"] != 0 for row in rows.values()),
                          "median_clip_delta_e": median(row["qc"]["garment_delta_e"] for row in rows.values() if row["qc"]["garment_delta_e"] is not None),
                          "neckline": dict(Counter(row[0] for row in visual_checks)), "sleeves": dict(Counter(row[1] for row in visual_checks)),
                          "both_visual_checks_passed": sum(row[:2] == ["pass", "pass"] for row in visual_checks),
                          "median_render_seconds": median(row["render_seconds"] for row in rows.values())}
    isolation = {}
    modes = {"E": "teacher-padding-isolation", "F": "teacher-padding-isolation", "G": "teacher-mask-isolation"}
    for variant, directory in modes.items():
        for index, row in load_records(root / directory, variant, 2).items():
            if not same_case(baseline[index], row):
                raise ValueError("Factor check changed the person/garment/seed")
            measures = isolation.setdefault(index, {mode: metrics[mode][index]["qc"]["black_padding_spill_pixels"] for mode in "AC"})
            measures[variant] = row["qc"]["black_padding_spill_pixels"]
    result = {"verified_comparison_renders": 64, "verified_followup_renders": 6, "variants": variants,
              "isolated_black_spill_pixels": isolation}
    write_json(main / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, default=Path("artifacts_archive/v60/evaluations"))
    summarize(parser.parse_args().evaluations)
