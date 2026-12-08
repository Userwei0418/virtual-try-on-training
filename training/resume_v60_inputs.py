"""Build a revision-scoped, hash-checked V6 resume payload from approved inputs."""

from collections import Counter, defaultdict
from hashlib import sha256 as digest
import json
from pathlib import Path
from shutil import copyfile

from training.archive import read_lines, sha256, write_json


PLAN = Path("datasets/teacher-plan.jsonl")
PEOPLE = Path("datasets/v531_source_manifest.jsonl")
V60 = Path("artifacts_archive/v60")
V53 = Path("artifacts_archive/v53")
GARMENTS = Path("data/garments_v60")
RESERVE = Path(".cache/v60/qc-reserve")


def copy_checked(source, target, expected=None):
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Expected a regular approved file: {source.name}")
    actual = sha256(source)
    if expected is not None and actual != expected:
        raise ValueError(f"Resume source SHA-256 mismatch: {source.name}")
    if target.is_file() and sha256(target) == actual:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, target)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def people_split(root):
    primary = read_lines(root / V53 / PEOPLE)
    known = {row["sample_id"] for row in primary}
    extra = [row for row in read_lines(root / RESERVE / PEOPLE) if row["sample_id"] not in known]
    entries = [(row, root / RESERVE) for row in extra if row["split"] == "val"]
    entries += [(row, root / V53) for row in primary]
    trained_jobs = {row["job_id"] for row in primary if row["split"] == "train"}
    trained_parents = {row["parent_sha256"] for row in primary if row["split"] == "train"}
    trained_hashes = [int(row["active_phash"], 16) for row in primary if row["split"] == "train"]
    final_jobs, final_parents = set(), set()
    for row, _ in entries:
        if (row["split"] != "val" or row["job_id"] in trained_jobs | final_jobs
                or row["parent_sha256"] in trained_parents | final_parents):
            continue
        if any((int(row["active_phash"], 16) ^ existing).bit_count() <= 8 for existing in trained_hashes):
            continue
        final_jobs.add(row["job_id"])
        final_parents.add(row["parent_sha256"])
        if len(final_jobs) == 40:
            break
    if len(final_jobs) < 40:
        raise ValueError("The independent final set requires 40 visually distinct person jobs")
    return [({**row, "v60_role": "final_holdout" if row["job_id"] in final_jobs or row["parent_sha256"] in final_parents
              else ("train" if row["split"] == "train" else "development")}, source) for row, source in entries]


def make_plan(original, people, catalog):
    training = [row for row in catalog if row["split"] == "train"]
    by_category = defaultdict(list)
    for row in sorted(training, key=lambda row: row["garment_id"]):
        by_category[row["category"]].append(row)
    # Reserve image-conditioned styles for checkpoint diagnostics without using
    # any final held-out garments to select or modify checkpoint training.
    dev = {row["garment_id"] for category in by_category.values() for row in category[:2]}
    active = {row["garment_id"]: row for row in training if row["garment_id"] not in dev}
    person_by_id = {row["sample_id"]: row for row, _ in people if row["v60_role"] != "final_holdout"}
    pending = [row for row in original if row["person_id"] in person_by_id]
    # Extra validation portraits are authorized separately in the reserve pool.
    assigned_people = {row["person_id"] for row in pending}
    for identifier in sorted(person_by_id.keys() - assigned_people):
        row = person_by_id[identifier]
        if row["split"] == "val":
            pending.extend([{**row, "person_id": identifier, "garment_id": f"reserve-{slot}",
                             "garment_category": None} for slot in range(4)])

    def group(row):
        return row["job_id"] if row["category_v53"] == "flow" else row["person_id"]

    allocated = defaultdict(set)
    use = Counter()
    for row in pending:
        garment = row["garment_id"]
        if garment in active:
            allocated[group(row)].add(garment)
            use[row["split"], garment] += 1
    replacements = {}
    result = []
    for row in pending:
        previous = row["garment_id"]
        cloth = active.get(previous)
        if cloth is None:
            key = (group(row), previous)
            if key not in replacements:
                options = (entry for key, entry in active.items() if key not in allocated[group(row)])
                replacements[key] = min(options, key=lambda item: (item["category"] != row["garment_category"],
                                            use[row["split"], item["garment_id"]], item["garment_id"]))
                allocated[group(row)].add(replacements[key]["garment_id"])
            cloth = replacements[key]
            use[row["split"], cloth["garment_id"]] += 1
        identifier = digest(f'{row["person_id"]}:{cloth["garment_id"]}'.encode()).hexdigest()
        result.append({**person_by_id[row["person_id"]], "person_id": row["person_id"], "sample_id": identifier,
                       "seed": int(identifier[:16], 16) % (2**63 - 1), "garment_id": cloth["garment_id"],
                       "garment_path": cloth["path"], "garment_category": cloth["category"], "garment_sha256": cloth["sha256"]})
    if len({row["sample_id"] for row in result}) != len(result):
        raise ValueError("Corrected plan contains duplicate sample IDs")
    return result, dev


def build(root, destination, decision):
    from training.garments_v60 import active_catalog

    people = people_split(root)
    full_catalog = active_catalog(root / GARMENTS)
    original = read_lines(root / V60 / PLAN)
    rows, dev = make_plan(original, people, full_catalog)
    for folder in ("training", "engine"):
        for source in sorted((root / folder).glob("*.py")):
            copy_checked(source, destination / folder / source.name)
    sample = Path("dist/assets/field-tee-photo.png")
    copy_checked(root / sample, destination / sample)
    for name in ("manifest.jsonl", "summary.json", "quality-exclusions.json"):
        copy_checked(root / GARMENTS / name, destination / GARMENTS / name)
    for row in read_lines(root / GARMENTS / "manifest.jsonl"):
        for field, checksum in (("path", "sha256"), ("alpha_mask", "alpha_sha256")):
            item = Path(row[field])
            if item.parts[0] not in ("train", "heldout") or item.name not in (f'{row["garment_id"]}.png', f'{row["garment_id"]}.alpha.png'):
                raise ValueError("Unrecognized garment catalog path")
            copy_checked(root / GARMENTS / item, destination / GARMENTS / item, row[checksum])
    for row, source in people:
        pair = Path(row["pair"])
        if pair.parent.as_posix() != "datasets/v531_inputs" or row["source_kind"] not in ("licensed_photo", "flow_photoreal"):
            raise ValueError("Unapproved V6 source path or license provenance")
        for name, checksum in (("person.png", row["input_sha256"]), ("pose33.npy", None)):
            copy_checked(source / pair / name, destination / V53 / pair / name, checksum)
    write_jsonl(destination / V53 / PEOPLE, [row for row, _ in people])
    write_jsonl(destination / V60 / PLAN, rows)
    feasibility = V60 / "evaluations/v60-feasibility.json"
    copy_checked(root / feasibility, destination / feasibility)
    weights = root / "artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors"
    copy_checked(weights, destination / "step1250.safetensors")
    receipt = {"decision": decision, "plan_sha256": sha256(destination / V60 / PLAN),
               "people_sha256": sha256(destination / V53 / PEOPLE), "attempts": dict(Counter(row["split"] for row in rows)),
               "final_person_jobs": len({row["job_id"] for row, _ in people if row["v60_role"] == "final_holdout"}),
               "development_garments": sorted(dev), "changed_or_new_pairs": len({row["sample_id"] for row in rows}
                                                                                 - {row["sample_id"] for row in original})}
    write_json(destination / "resume-inputs.json", receipt)
    write_json(destination / V60 / "evaluations/teacher-preprocessing-decision.json", decision)
    return receipt
