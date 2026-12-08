"""Combine the 66-cache measurements with the local visual review ledger."""

import argparse
from collections import Counter
from math import ceil
import json
from pathlib import Path

from training.archive import write_json


# These are the numbered contact-sheet rows, with the specific visible defect
# or ambiguity recorded independently of the numerical confidence checks.
VISUAL = {
    3: ("dark_fabric", "Dark stripes are part of the sweater; the near-black detector clears the cloth."),
    4: ("black_spill", "Flat black band across the lower torso; missing hood and collar."),
    5: ("seam_review", "The contact sheet shows no obvious cut near the hair and room edge at this scale."),
    6: ("neckline", "V-neck tee becomes an off-shoulder top."),
    7: ("black_spill", "The black lower torso is spurious; chest lettering survives while the polo collar is missing."),
    8: ("sleeve_type", "Sleeveless target keeps broad sleeve coverage and has a black lower region."),
    16: ("retained_logo", "The old orange dinosaur graphic survives although the intended sweater is plain black."),
    18: ("fidelity_control", "Colorful front print, round neck and short sleeves are recognizable."),
    19: ("sleeve_type", "High-neck long sleeves turn into a sleeveless, deep-neck garment."),
    21: ("black_wedge", "Dark blocks at the image edges and an unstable sleeve outline."),
    22: ("neckline", "Strapless dress is rendered with covered shoulders."),
    24: ("neckline", "Hoodie becomes an open lapel and deep V although the numeric geometry gates pass."),
    25: ("sleeve_type", "Printed tank becomes a short-sleeve tee."),
    27: ("neckline", "Deep V replaces the polo collar and is missed by the baseline numeric precheck."),
    29: ("fidelity_control", "The polo collar, placket and short sleeves are preserved."),
    31: ("sleeve_type", "Long hoodie sleeves become short sleeves around the table pose."),
    32: ("false_retained_clothes", "White jersey replaced by white BICYCLES print; source lettering and maroon trim are absent."),
    35: ("retained_collar", "White old collar edge remains below the chin over the black crew neck."),
    37: ("sleeve_type", "Tank top retains the old hoodie shoulder silhouette."),
    38: ("retained_collar", "Source stand-collar shape remains behind the chin."),
    39: ("retained_clothes", "A large section of the old black jacket remains on the torso."),
    40: ("black_spill", "Black spill and edits on the second person; unsuitable centered-person source."),
    42: ("background_repaint", "The scene changes inside the edge of the edit and the replacement becomes a dark block."),
    46: ("fidelity_control", "Light long-sleeve garment render is plausible within the visible crop."),
    50: ("black_spill", "Black line below the gray zip hoodie and distorted collar near the first neck row."),
    51: ("seam_review", "Sleeveless cut looks plausible while a lower edge artefact still needs inspection."),
    52: ("sleeve_type", "Spaghetti straps and shoulders are painted as a closed crew-neck top."),
    56: ("black_spill", "Dark tank target becomes an almost textureless black short-sleeve block."),
    59: ("black_spill", "Blue striped chest panel is surrounded by an opaque black block."),
    60: ("sleeve_type", "The brown jacket color is close but evident long sleeves become short."),
    63: ("black_spill", "Solid black block erases the intended blue zipper treatment."),
}


def run(source, destination):
    payload = json.loads(source.read_text())
    cases = payload["cases"]
    if len(cases) != 66:
        raise ValueError("Expected the pinned 66 cached outputs")
    reasons = Counter()
    results = []
    prior_passes = 0
    for index, row in enumerate(cases):
        qc = row["qc"]
        shape = qc["garment_shape"].get("strong_mismatch_reasons", [])
        reasons.update(shape)
        prior_passes += not row["rejections"] and bool(shape)
        record = {"index": index, "sample_id": row["sample_id"], "raw_sha256": row["raw_sha256"],
                  "original_precheck": row["rejections"], "shape_flags": shape,
                  "cloth_color_match_ratio": qc["retained_original_clothes_ratio"],
                  "structured_old_clothes_ratio": qc["structured_original_clothes_ratio"]}
        if index in VISUAL:
            category, description = VISUAL[index]
            record.update(visual_observation=category, note=description)
        results.append(record)

    reference = (18, 29, 32)
    lpips_max = max(cases[i]["qc"]["garment_lpips"] for i in reference)
    delta_e_max = max(cases[i]["qc"]["garment_delta_e"] for i in reference)
    thresholds = {"raw_background_psnr_db_min": 35, "retained_clothes_ratio_review_at": .03,
                  "face_alpha_max": 0, "top_black_wedge_pixels_max": 0, "black_padding_spill_pixels_max": 0,
                  "disocclusion_seam_rgb_max": 12, "sleeveless_upper_arm_clothes_mismatch_at": .78,
                  "long_sleeve_upper_arm_skin_mismatch_at": .65, "long_sleeve_upper_arm_clothes_mismatch_below": .22,
                  "high_neck_deep_skin_mismatch_at": .62, "high_neck_deep_clothes_mismatch_below": .20,
                  "cached_set_lpips_review_above": ceil((lpips_max + .02)*100)/100,
                  "cached_set_delta_e_review_above": ceil(delta_e_max + 2.)}
    verdict = {"cached_samples": len(cases), "original_numeric_passes": payload["numerical_prechecks_passed"],
               "shape_rejection_reasons": dict(reasons), "previous_passes_caught_by_shape": prior_passes,
               "visual_examples_with_notes": len(VISUAL), "offline_review_thresholds": thresholds,
               "reference_controls": list(reference), "control_maximums": {"lpips": lpips_max, "delta_e": delta_e_max},
               "supports_training_fidelity_cutoff": False, "required_corrected_calibration_samples": 200,
               "cases": results}
    write_json(destination, verdict)
    print({key: value for key, value in verdict.items() if key != "cases"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    directory = Path("artifacts_archive/v60/evaluations/offline-calibration-shape")
    p.add_argument("--metrics", type=Path, default=directory / "metrics.json")
    p.add_argument("--report", type=Path, default=directory / "review-and-thresholds.json")
    args = p.parse_args()
    run(args.metrics, args.report)
