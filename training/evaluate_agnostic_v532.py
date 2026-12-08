"""Re-composite the six cached V5.3.1 Teacher outputs without loading diffusion."""

import argparse
import json
from pathlib import Path
from shutil import copy2
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from engine.livemirror_engine import sized_maps
from training.agnostic_v53 import match_disoccluded_background
from training.archive import sha256, write_json
from training.evaluate_agnostic_v52 import make_sheet
from training.evaluate_agnostic_v53 import IDS_V53, quality_failures, top_black_wedge_pixels
from training.real_sources_v31 import SemanticParser
from training.teacher_v30 import psnr


GATE_V532 = Path("evaluations/v532-ab-metrics.json")
SOURCE = Path("evaluations/v531/samples")
SAMPLES = "v532/samples"


def image(path, mode="RGB"):
    with Image.open(path) as item:
        return np.asarray(item.convert(mode))


def recompose(archive, row, parser):
    source_path = archive / row["input"]
    if sha256(source_path) != row["sha256"]:
        raise ValueError(f"Input SHA-256 changed: {row['id']}")
    original = image(source_path)
    height, width = original.shape[:2]
    source = archive / SOURCE / row["id"]
    target = archive / "evaluations" / SAMPLES / row["id"]
    target.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = row["roi"]
    raw_path = source / "teacher-raw-roi.png"
    raw_digest = sha256(raw_path)
    previous = row["teacher"]
    if raw_digest != previous["raw_roi_sha256"]:
        raise ValueError(f"Cached Teacher SHA-256 mismatch: {row['id']}")
    raw = original.copy()
    raw[y0:y1, x0:x1] = image(raw_path)
    erased = image(source / "final-mask.png", "L") > 127
    alpha = image(source / "teacher-alpha.png", "L").astype(np.float32) / 255
    if alpha[~erased].any() or previous["face_alpha"] != 0:
        raise ValueError(f"Cached alpha violated erasure or identity: {row['id']}")
    old = sized_maps(parser(original), (width, height))
    new = sized_maps(parser(raw), (width, height))
    new_person = (new[..., 1:].sum(axis=-1) >= .35) | (new[..., 4] >= .25)
    colors = match_disoccluded_background(original, raw, old, new, erased, erased, new_person)
    if not np.array_equal(colors[new_person | ~erased], raw[new_person | ~erased]):
        raise AssertionError("Background correction modified a person or exterior pixel")
    output = np.rint(original + alpha[..., None] * (colors - original)).astype(np.uint8)
    if not np.array_equal(output[alpha == 0], original[alpha == 0]):
        raise AssertionError("Learned edit changed a hard identity or exterior pixel")
    scene = (old[..., 0] >= .90) & ~erased
    source_cloth = (old[..., 4] >= .50) & erased
    rebuilt = sized_maps(parser(output), (width, height))[..., 4] >= .35
    retained = source_cloth & rebuilt & (cv2.absdiff(original, output).max(axis=-1) < 28)
    stats = {**previous, "raw_background_psnr_db": psnr(original, raw, scene), "background_psnr_db": psnr(original, output, scene),
             "scene_pixels": int(scene.sum()), "top_black_wedge_pixels": top_black_wedge_pixels(original, output, new[..., 4], erased),
             "retained_original_clothes_ratio": float(retained.sum() / source_cloth.sum()) if source_cloth.any() else None,
             "unchanged_alpha_sha256": sha256(source / "teacher-alpha.png"), "raw_roi_sha256": raw_digest}
    if row["id"] == "wide_outerwear":
        trace = output[25, 340:361].mean(axis=1)
        stats["seam_probe"] = {"x": [340, 360], "y": 25, "mean_rgb": trace.tolist(),
                               "step_rgb": float(abs(trace[-1] - trace[0])),
                               "max_adjacent_step_rgb": float(np.abs(np.diff(trace)).max())}
    row["teacher"] = stats
    row["teacher_gate_failures"] = quality_failures(stats, background_floor=38, retained_ceiling=.035)
    preview = image(source / "condition-preview.png")
    for name in ("condition-preview.png", "final-mask.png", "teacher-alpha.png", "lora.png", "lora-alpha.png"):
        copy2(source / name, target / name)
    Image.fromarray(output).save(target / "teacher.png")
    print(f"V5.3.2 {row['id']}: {stats['raw_background_psnr_db']:.2f} dB, {row['teacher_gate_failures']}", flush=True)
    return {"rgb": original, "preview": preview}


def run(archive):
    started = perf_counter()
    cv2.setNumThreads(2)
    report = json.loads((archive / "evaluations/v531-ab-metrics.json").read_text())
    if tuple(row["id"] for row in report["cases"]) != IDS_V53:
        raise ValueError("V5.3.2 requires all six pinned cached renders")
    parser = SemanticParser()
    rows = report["cases"]
    cases = [recompose(archive, row, parser) for row in rows]
    all_six_zero = all(row["teacher"]["top_black_wedge_pixels"] == 0 for row in rows)
    wide = next(row["teacher"] for row in rows if row["id"] == "wide_outerwear")
    numeric = all_six_zero and all(not row["teacher_gate_failures"] for row in rows if row["pose_valid_for_gate"])
    review = {"revision": "v532", "cases": rows, "source_revision": report["source_revision"],
              "source_gpu": report["gpu"], "source_dtype": report["dtype"], "recomposition_device": "cpu",
              "source_report_sha256": sha256(archive / "evaluations/v531-ab-metrics.json"),
              "elapsed_seconds": perf_counter() - started, "all_six_zero_black_wedges": all_six_zero,
              "automatic_gate_passed": numeric,
              "seam_step_under_5": max(wide["seam_probe"]["step_rgb"], wide["seam_probe"]["max_adjacent_step_rgb"]) < 5.,
              "visual_gate_passed": None, "phase2_approved": False,
              "lora_column": "Cached V5.3.1 Step-1250 comparison"}
    make_sheet(archive, cases, rows, lora_steps=3, samples=SAMPLES, name="v532-ab-overview.jpg")
    write_json(archive / GATE_V532, review)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive/v53"))
    run(parser.parse_args().archive)
