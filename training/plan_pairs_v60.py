"""Build deterministic, stratified V6.0 person/garment pair assignments."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import random

from training.archive import SEED, append_record, read_lines, write_json
from training.garments_v60 import LIBRARY, active_catalog
from training.prepare_webcam_v53 import MANIFEST_V53


PLAN = Path("datasets/teacher-plan.jsonl")


def assignments(people, garments):
    rng = random.Random(SEED)
    training = [g for g in garments if g["split"] == "train"]
    if len(training) < 300 or len(garments) - len(training) < 40:
        raise ValueError("The garment library has not passed its train/holdout gate")
    category_counts = Counter()
    frequency = Counter()
    validation_categories = Counter()
    validation_frequency = Counter()
    groups = defaultdict(list)
    for person in people:
        # Train with the same garment across adjacent Flow frames.
        group = person["job_id"] if person["category_v53"] == "flow" else person["sample_id"]
        groups[person["split"], group].append(person)
    result = []
    for (split, _), block in sorted(groups.items(), key=lambda row: (row[0][0] != "train", -len(row[1]), row[0][1])):
        available = training.copy()
        rng.shuffle(available)
        for _ in range(4):
            if split == "train":
                cloth = min(available, key=lambda g: (frequency[g["garment_id"]] >= 10,
                                                     category_counts[g["category"]], frequency[g["garment_id"]]))
            else:
                cloth = min(available, key=lambda g: (validation_categories[g["category"]],
                                                     validation_frequency[g["garment_id"]]))
            available.remove(cloth)
            if split == "train":
                frequency[cloth["garment_id"]] += len(block)
                category_counts[cloth["category"]] += len(block)
            else:
                validation_categories[cloth["category"]] += len(block)
                validation_frequency[cloth["garment_id"]] += len(block)
            for person in block:
                pair_key = sha256(f'{person["sample_id"]}:{cloth["garment_id"]}'.encode()).hexdigest()
                result.append({**person, "person_id": person["sample_id"], "sample_id": pair_key,
                               "garment_id": cloth["garment_id"], "garment_category": cloth["category"],
                               "garment_path": cloth["path"], "garment_sha256": cloth["sha256"],
                               "seed": int(pair_key[:16], 16) % (2**63 - 1)})
    minimum = min((frequency[g["garment_id"]] for g in training), default=0)
    if minimum < 10:
        raise ValueError(f"Garment pairing minimum not met: {minimum}")
    return result, {"per_garment_minimum_attempts": minimum, "distinct_train_garments": len(frequency),
                    "by_split": dict(Counter(row["split"] for row in result)), "train_categories": dict(category_counts),
                    "distinct_seen_validation_garments": len(validation_frequency),
                    "validation_categories": dict(validation_categories)}


def run(person_archive, garment_root, archive):
    records, summary = assignments(read_lines(person_archive / MANIFEST_V53), active_catalog(garment_root))
    path = archive / PLAN
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    for row in records:
        append_record(temporary, row)
    temporary.replace(path)
    write_json(archive / "datasets/teacher-plan-summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--person-archive", type=Path, default=Path("artifacts_archive/v53"))
    p.add_argument("--garments", type=Path, default=LIBRARY)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v60"))
    args = p.parse_args()
    run(args.person_archive, args.garments, args.archive)
