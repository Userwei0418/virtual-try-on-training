"""Measure pose-conditioned garment construction on every completed ablation image."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from engine.fashn_mlx import local_pose_detector
from engine.livemirror_engine import sized_maps
from training.agnostic_v53 import apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import read_lines, write_json
from training.evaluate_agnostic_v52 import prepare
from training.fashn_v15 import FAST, FashnV15, upstream
from training.garment_shape_v60 import garment_shape
from training.plan_pairs_v60 import PLAN
from training.real_sources_v31 import SemanticParser


def run(args):
    _, pose, _ = upstream(str(args.source))
    runtime = FashnV15.__new__(FashnV15)
    runtime.shape = FAST
    runtime.detector = local_pose_detector(pose, args.weights)
    runtime.draw_pose = pose.draw_pose
    parser = SemanticParser()
    plan = {r["sample_id"]: r for r in read_lines(args.archive / PLAN)}
    reports = {variant: json.loads((args.matrix / f"{variant}-metrics.json").read_text())["cases"] for variant in "ABCD"}
    cases = sorted({row["case"] for entries in reports.values() for row in entries})
    completions = {variant: [] for variant in reports}
    for index in cases:
        candidates = {variant: record for variant, rows in reports.items() for record in rows if record["case"] == index}
        source = plan[next(iter(candidates.values()))["sample_id"]]
        folder = args.people / source["pair"]
        with Image.open(folder / "person.png") as original:
            rgb = np.asarray(original.convert("RGB"))
        landmarks = np.load(folder / "pose33.npy", allow_pickle=False)
        case = prepare(rgb, parser, lambda _: landmarks, runtime, str(args.source), select_roi=visible_roi_v53,
                       make_agnostic=apache2_clothing_agnostic_v53)
        for variant, record in candidates.items():
            image = args.matrix / f"case-{index:02d}" / f"{variant}.jpg"
            with Image.open(image) as photo:
                rgb = np.asarray(photo.convert("RGB"))
            target = sized_maps(parser(rgb), (rgb.shape[1], rgb.shape[0]))
            shape = garment_shape(case, target, source["garment_category"])
            completions[variant].append({"case": index, "raw_sha256": record["raw_sha256"], "shape": shape})
    metrics = {}
    for name, rows in completions.items():
        metrics[name] = {"scored": len(rows), "automatic_shape_flags": dict(Counter(
            flag for row in rows for flag in row["shape"].get("strong_mismatch_reasons", []))),
            "upper_arm_evidence": sum(bool(row["shape"]["upper_arms"]) for row in rows),
            "neckline_evidence": sum(len(row["shape"]["neck_profile"]) >= 2 for row in rows), "cases": rows}
    write_json(args.matrix / "shape-metrics.json", metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=Path("artifacts_archive/v60"))
    cli.add_argument("--matrix", type=Path, default=Path("artifacts_archive/v60/evaluations/teacher-ablation"))
    cli.add_argument("--people", type=Path, default=Path("artifacts_archive/v53"))
    cli.add_argument("--weights", type=Path, default=Path(".cache/v4-fashn-weights"))
    cli.add_argument("--source", type=Path, default=Path(".cache/fashn-src/src/fashn_vton"))
    cv2.setNumThreads(1)
    run(cli.parse_args())
