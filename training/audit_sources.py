"""Verify candidate pool provenance and record source-only pose QC."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

from training.archive import read_lines, sha256, write_json
from training.coordinates import crop_box
from training.teacher_factory import PoseReader, qc

BASE = Path("artifacts_archive")
SOURCES = BASE / "datasets/sources/cc0_frames"
BLIND = BASE / "datasets/blind_test_6"


def assemble(archive):
    datasets = archive / "datasets"
    sources = datasets / "sources/cc0_frames"
    blind = datasets / "blind_test_6"
    source_rows = read_lines(sources / "source_pool.jsonl")
    blind_rows = read_lines(blind / "blind_sources.jsonl")
    if len(source_rows) < 600 or len(blind_rows) != 6:
        raise RuntimeError("Source render or six-pose blind set incomplete")
    verify_blind = {sha256(blind / row["file"]) for row in blind_rows}
    reader = PoseReader()
    manifest = datasets / "dataset_manifest.jsonl"
    if any(row.get("teacher_revision") and row["split"] != "blind_test" for row in read_lines(manifest)):
        raise RuntimeError("Preserve generated Teacher records before rebuilding the source inventory")
    temporary = manifest.with_suffix(".tmp")
    size_check = {}
    with temporary.open("w", encoding="utf-8") as out:
        for folder, rows in ((sources, source_rows), (blind, blind_rows)):
            for row in rows:
                path = folder / row["file"]
                checksum = sha256(path)
                if folder == sources and checksum in verify_blind:
                    raise RuntimeError(f"Blind-set overlap: {path.name}")
                with Image.open(path) as png:
                    rgb = np.array(png.convert("RGB"))
                pose = reader(rgb)
                present = None if pose is None else crop_box(pose, rgb.shape[1], rgb.shape[0])
                record = {**row, "input_sha256": checksum, "pose_33": None if pose is None else pose.tolist(),
                          "crop_xywh": present, "source_qc": "passed" if present else "pose_or_crop_missing",
                          "status": "pending_teacher", "accepted": False}
                teacher = blind / f"fashn-{row['sample_id']}.png"
                if folder == blind and teacher.exists():
                    with Image.open(teacher) as label:
                        output = np.array(label.convert("RGB"))
                    detected = reader(output)
                    stats, issues = qc(rgb, output, pose, detected)
                    record.update(status="prior_teacher_reference", qc_metrics=stats, qc_reasons=issues,
                                  teacher_pose_33=None if detected is None else detected.tolist(),
                                  teacher_sha256=sha256(teacher),
                                  teacher_revision="7c0f10af3f91ad4048fe9729c470a13ef905d25a")
                out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                key = row["split"] + ("_pose_valid" if present else "_pose_missing")
                size_check[key] = size_check.get(key, 0) + 1
    os.replace(temporary, manifest)
    validation_subjects = {r["identity"] for r in source_rows if r["split"] == "val"}
    training_subjects = {r["identity"] for r in source_rows if r["split"] == "train"}
    if validation_subjects & training_subjects:
        raise ValueError("Training and validation identities overlap")
    write_json(archive/"training_logs/source_pool_summary.json",
               {"total_base_frames": len(source_rows), "subjects": len(training_subjects | validation_subjects),
                "train_subjects": len(training_subjects), "validation_subjects": len(validation_subjects),
                "blind_overlap": 0, "counts": size_check, "teacher_pairs_generated": 0})
    payload = datasets / "sources/cc0-source-frames.zip"
    with ZipFile(payload, "w", ZIP_DEFLATED) as zip_file:
        for path in sorted(sources.iterdir()):
            zip_file.write(path, path.name)
    print(json.dumps(size_check),payload,sha256(payload))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,default=BASE)
    assemble(parser.parse_args().archive)
