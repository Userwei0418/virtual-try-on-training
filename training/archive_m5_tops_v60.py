"""Package reviewed V6 tops evidence without collecting unrelated workspace media."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import tarfile

from training.archive import read_lines, sha256, write_json
from training.prepare_webcam_v50 import PHOTOGRAPH_LICENSES


PAIR_ASSETS = {"garment.png", "wider-source.png", "teacher-raw.png", "teacher-composite.png", "trajectory.npz", "fast-condition.npz"}
REPORTS = {"candidate-summary.json", "portrait-replacement-review.json", "sleeve-pairing-review.json", "candidates.jsonl",
           "initial-candidates.jsonl", "pre-coverage-candidates.jsonl",
           "teacher-progress.json", "acceptance.json", "accepted.jsonl", "rejected.jsonl", "pending-visual.jsonl", "visual-review.jsonl",
           "pipeline-status.json", "dev-comparison.json", "dev-promotion.json", "loss-curves.png",
           "environment.json", "teacher-summary.json", "source-run.json", "raw-review.jsonl"}


def package_pairs(output, rows, target, *, name_pattern=r"train-\d{3}"):
    pending = target.with_name(f".{target.name}.pending")
    records = []
    files = []
    for row in rows:
        if (not re.fullmatch(name_pattern, row["name"]) or row["split"] != "train"
                or row["source_kind"] != "licensed_photo" or row["license"] not in PHOTOGRAPH_LICENSES):
            raise ValueError("Unexpected portrait or split in the tops release")
        directory = output / row["name"]
        receipt_path = directory / "teacher.json"
        if not receipt_path.is_file():
            continue
        receipt = json.loads(receipt_path.read_text())
        if receipt["sample_id"] != row["sample_id"] or set(receipt["files"]) - PAIR_ASSETS:
            raise ValueError(f"Pair provenance changed: {row['name']}")
        files.append(receipt_path)
        for filename, expected in receipt["files"].items():
            path = directory / filename
            if path.is_symlink() or sha256(path) != expected:
                raise ValueError(f"Pair file changed: {path}")
            files.append(path)
        records.append({"name": row["name"], "person_id": row["person_id"], "garment_id": row["garment_id"],
            "category": row["garment_category"], "teacher_sha256": sha256(receipt_path),
            "model_seconds": receipt["model_seconds"], "rejections": receipt["qc"]["rejections"],
            "face_alpha": receipt["qc"].get("face_alpha"), "black_padding_spill_pixels": receipt["qc"].get("black_padding_spill_pixels"),
            "top_black_wedge_pixels": receipt["qc"].get("top_black_wedge_pixels")})
    if not files:
        return None, records
    with pending.open("wb") as stream:
        with subprocess.Popen(["zstd", "-3", "-T2", "--quiet", "--stdout"], stdin=subprocess.PIPE, stdout=stream) as compressor:
            with tarfile.open(fileobj=compressor.stdin, mode="w|") as archive:
                for path in files:
                    archive.add(path, arcname=path.relative_to(output), recursive=False)
            compressor.stdin.close()
            if compressor.wait() != 0:
                raise RuntimeError("Zstandard failed while packing the Teacher pairs")
    subprocess.run(["zstd", "--test", "--quiet", str(pending)], check=True)
    pending.replace(target)
    return target, records


def package(output):
    rows = read_lines(output / "candidates.jsonl")
    summary = json.loads((output / "candidate-summary.json").read_text())
    if len(rows) != summary["count"] or summary["candidates_sha256"] != sha256(output / "candidates.jsonl"):
        raise ValueError("Expected the verified input split")
    source_path = output / "source-run.json"
    inherited = {}
    if source_path.is_file():
        source = json.loads(source_path.read_text())
        if Path(source["run"]).name != source["run"]:
            raise ValueError("An inherited archive must come from a sibling run")
        manifest = output.parent / source["run"] / "MANIFEST.json"
        if sha256(manifest) != source["manifest_sha256"]:
            raise ValueError("Inherited Teacher archive has changed")
        inherited = {row["name"]: row for row in json.loads(manifest.read_text())["teacher_receipts"]}
        if len(inherited) != source["preserved_receipts"]:
            raise ValueError("Inherited Teacher count has changed")
    categories = defaultdict(list)
    for row in rows:
        if row["name"] in inherited:
            prior = inherited[row["name"]]
            if row["person_id"] != prior["person_id"] or row["garment_id"] != prior["garment_id"]:
                raise ValueError(f"Inherited Teacher pair changed: {row['name']}")
            if sha256(output / row["name"] / "teacher.json") != prior["teacher_sha256"]:
                raise ValueError(f"Inherited Teacher receipt changed: {row['name']}")
            continue
        category = row["garment_category"]
        if not re.fullmatch(r"[a-z_]+", category):
            raise ValueError(f"Unexpected garment category: {category}")
        categories[category].append(row)
    bundles = {}
    pairs = []
    for category, group in sorted(categories.items()):
        target = output / f"teacher-pairs-{category}.tar.zst"
        bundle, records = package_pairs(output, group, target)
        if bundle is not None:
            bundles[bundle] = len(records)
            pairs.extend(records)
    pairs = sorted([*inherited.values(), *pairs], key=lambda row: row["name"])
    accepted = read_lines(output / "accepted.jsonl")
    rejected = read_lines(output / "rejected.jsonl")
    times = [row["model_seconds"] for row in pairs if "sample_processing_error" not in row["rejections"]]
    write_json(output / "teacher-summary.json", {"attempted": len(pairs), "total_candidates": len(rows),
        "accepted": len(accepted), "rejected": len(rejected), "pending_visual": len(read_lines(output / "pending-visual.jsonl")),
        "raw_reclaimed": sum(row.get("qc_approval") == "raw_canvas_visual" for row in accepted),
        "inherited_pairs": len(inherited), "new_pairs_archived": len(pairs) - len(inherited),
        "accepted_by_category": dict(Counter(row["garment_category"] for row in accepted)),
        "rejection_reasons": dict(Counter(reason for row in rejected for reason in row["reasons"])),
        "measured_model_seconds_total": sum(times), "model_seconds_median": median(times) if times else None,
        "zero_face_alpha_count": sum(row["face_alpha"] == 0 for row in pairs),
        "zero_top_black_wedge_count": sum(row["top_black_wedge_pixels"] == 0 for row in pairs)})
    allowed = [path for path in output.iterdir() if path.name in REPORTS and path.is_file()]
    allowed.extend(bundles)
    allowed.extend(path for path in output.glob("review-*.jpg") if path.is_file())
    for directory in ("baseline", "dev", "blind", "release", "hem-check"):
        allowed.extend(path for path in (output / directory).rglob("*")
                       if path.is_file() and path.suffix in (".jpg", ".json", ".jsonl"))
    for checkpoint in sorted((output / "checkpoints").glob("update-*")):
        if (checkpoint / "checkpoint.json").is_file():
            allowed.extend(path for path in checkpoint.iterdir() if path.suffix in (".safetensors", ".json", ".jsonl"))
    if any(path.is_symlink() for path in allowed):
        raise ValueError("The release cannot resolve symlinks")
    files = {str(path.relative_to(output)): {"sha256": sha256(path), "bytes": path.stat().st_size} for path in sorted(set(allowed))}
    write_json(output / "MANIFEST.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "teacher_pairs_archived": len(pairs), "inherited_pair_count": len(inherited), "teacher_receipts": pairs,
        "teacher_bundles": {path.name: count for path, count in bundles.items()}, "files": files})
    print(f"Archived {len(pairs)} teacher receipts and {len(files)} release files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    package(parser.parse_args().output)
