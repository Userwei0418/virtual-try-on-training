"""Merge the licensed reserve into a run while keeping held-out groups isolated."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import tempfile

from training.archive import read_lines, sha256, write_json

PHOTO_ID = re.compile(r"oi-[0-9a-f]{16}\Z")
PAIR_FILES = ("person.jpg", "pose33.npy", "parse6.npz")


def merge(archive, reserves, dry_run):
    archive = archive.resolve()
    data = archive / "datasets"
    registry = data / "open_images_train.jsonl"
    training = read_lines(registry)
    validation = read_lines(data / "open_images_validation.jsonl")
    heldout = data / "v40_heldout_groups.json"
    blocked = set(json.loads(heldout.read_text())["groups"]) | {row["job_id"] for row in validation}
    originals = {row["original_sha256"] for row in training + validation}
    signatures = [int(row["perceptual_hash"], 16) for row in training + validation]
    ids = {row["sample_id"] for row in training + validation}
    counts = Counter()
    additions = []
    for root in reserves:
        root = root.resolve()
        for listed in sorted((root / "datasets").glob("open_images_*.jsonl")):
            if listed.name.endswith("_screening.jsonl"):
                continue
            for row in read_lines(listed):
                photo = row["sample_id"]
                if row["source_kind"] != "licensed_photo" or row["split"] != "train" or not PHOTO_ID.fullmatch(photo):
                    raise ValueError(f"Invalid reserve training photo: {photo}")
                if row["job_id"] in blocked:
                    counts["heldout_group"] += 1
                    continue
                if photo in ids or row["original_sha256"] in originals:
                    counts["same_photo"] += 1
                    continue
                signature = int(row["perceptual_hash"], 16)
                if any((signature ^ other).bit_count() <= 6 for other in signatures):
                    counts["near_duplicate"] += 1
                    continue
                origin = (root / row["pair"]).resolve()
                if not origin.is_relative_to(root / "datasets") or origin.name != photo:
                    raise ValueError(f"Reserve source path does not match {photo}")
                if not all((origin / name).is_file() for name in PAIR_FILES) or sha256(origin / "person.jpg") != row["input_sha256"]:
                    raise ValueError(f"Source asset is missing or has changed: {photo}")
                relative = Path("datasets/open_images_train") / photo
                if not dry_run:
                    destination = archive / relative
                    if destination.exists():
                        if not all(sha256(origin / name) == sha256(destination / name) for name in PAIR_FILES):
                            raise ValueError(f"Existing source differs from reserve: {photo}")
                    else:
                        with tempfile.TemporaryDirectory(prefix=".reserve-", dir=destination.parent) as staging:
                            staged = Path(staging) / photo
                            shutil.copytree(origin, staged)
                            staged.replace(destination)
                additions.append({**row, "pair": relative.as_posix()})
                signatures.append(signature)
                ids.add(photo)
                originals.add(row["original_sha256"])
                counts["accepted"] += 1
    summary = {"previous_candidates": len(training), "reserve_candidates": len(additions),
               "total_candidates": len(training) + len(additions), "filter_counts": dict(counts), "dry_run": dry_run}
    if not dry_run:
        if additions:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=data, delete=False) as temp:
                staging = Path(temp.name)
                for row in training + additions:
                    temp.write(json.dumps(row) + "\n")
            staging.replace(registry)
        receipt = data / "v31_candidate_reserve_merge.json"
        if additions or not receipt.is_file():
            write_json(receipt, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive/v30"))
    parser.add_argument("reserves", nargs="+", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    merge(**vars(parser.parse_args()))
