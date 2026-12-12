"""Screen and pin V7.1 inputs while the held-out catalog stays metadata-only."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from training import evaluate_u1pro_v71 as base
from training.archive import read_lines, sha256, write_json
from training.curate_m5_v60 import garment_pool
from training.curate_m5_v70b import DEV, LIBRARY
from training.garments_v60 import active_catalog
from training.prepare_webcam_v50 import PHOTOGRAPH_LICENSES
from training.resume_v60_inputs import copy_checked, make_plan, people_split, write_jsonl
from training.run_sense_batch_v71 import BATCH, QUOTAS, SEED

PREVIEW = Path(".cache/v71/batch80")
NATIVE = Path("artifacts_archive/v70/m5-v70b-overnight")
PEOPLE = Path(".cache/v70b/targeted/portrait-options.json")
SHORT = {"tshirt", "polo", "shirt_blouse"}


def isolated_people():
    people = people_split(Path.cwd())
    dev = [base.read_json(DEV / f"dev-{i:02d}" / "inputs.json") for i in range(1, 19)]
    parents = {r["parent_sha256"] for r in dev}
    restricted = [r for r, _ in people if r["v60_role"] != "train" or r["parent_sha256"] in parents]
    return people, dev, restricted


def is_near(phash, candidates, distance):
    value = int(phash, 16)
    return any((value ^ int(other, 16)).bit_count() <= distance for other in candidates)


def isolation_check(rows, *, strict_people=False):
    people, dev, restricted = isolated_people()
    catalog = active_catalog(LIBRARY)
    _, reserved = make_plan(read_lines(Path("artifacts_archive/v60/datasets/teacher-plan.jsonl")), people, catalog)
    reserved |= {r["garment_id"] for r in dev}
    blocked_garments = [r for r in catalog if r["split"] == "heldout" or r["garment_id"] in reserved]
    blocked_ids = reserved | {r["garment_id"] for r in blocked_garments}
    blocked_sha = {r[field] for r in blocked_garments for field in ("sha256", "source_sha256")}
    blocked_phash = [r["phash"] for r in blocked_garments]
    valid_people = {r["sample_id"]: r for r, _ in people if r["v60_role"] == "train"}
    valid_garments = {r["garment_id"]: r for r in catalog if r["split"] == "train"}
    jobs = {r["job_id"] for r in restricted}
    parents = {r["parent_sha256"] for r in restricted}
    hashes = [r["active_phash"] for r in restricted]
    pairs, content = set(), set()
    source_ids, content_hashes = set(), []
    for row in rows:
        person = valid_people[row["person_id"]]
        garment = valid_garments[row["garment_id"]]
        if ((row["parent_sha256"], row["job_id"], row["active_phash"]) != (
                person["parent_sha256"], person["job_id"], person["active_phash"])
                or row["garment_sha256"] != garment["sha256"] or row["garment_phash"] != garment["phash"]):
            raise ValueError(f"Training metadata mismatch: {row['name']}")
        if (row["split"] != "train" or row["license"] not in PHOTOGRAPH_LICENSES or not row["license_url"]
                or row["source_kind"] != "licensed_photo" or row["garment_license"] != garment["license"]
                or row["job_id"] in jobs or row["parent_sha256"] in parents
                or is_near(row["active_phash"], hashes, 8) or row["garment_id"] in blocked_ids
                or {garment["sha256"], garment["source_sha256"]} & blocked_sha
                or is_near(row["garment_phash"], blocked_phash, 5)):
            raise ValueError(f"Held-out overlap or source problem: {row['name']}")
        identity = (row["person_id"], row["garment_id"])
        pair_hash = (row["parent_sha256"], row["garment_sha256"])
        if identity in pairs or pair_hash in content:
            raise ValueError(f"Duplicate training pair: {row['name']}")
        if strict_people and (row["job_id"] in source_ids or is_near(row["active_phash"], content_hashes, 8)):
            raise ValueError(f"Portrait group repeated in batch: {row['name']}")
        pairs.add(identity)
        content.add(pair_hash)
        source_ids.add(row["job_id"])
        content_hashes.append(row["active_phash"])
    return {"pairs": len(rows), "distinct_person_groups": len(source_ids), "dev_metadata_records": len(dev),
            "heldout_metadata_records": sum(r["split"] == "heldout" for r in catalog),
            "heldout_image_reads": 0, "person_phash_max_excluded": 8, "garment_phash_max_excluded": 5}


def sheet(label, rows, cloth=False):
    for start in range(0, len(rows), 48):
        width, height = 144, 160
        output = Image.new("RGB", (8 * width, 6 * height), "white")
        pen = ImageDraw.Draw(output)
        for offset, row in enumerate(rows[start:start+48]):
            x, y = (offset % 8)*width, (offset//8)*height
            if cloth:
                with Image.open(LIBRARY / row["path"]) as photo:
                    white = Image.new("RGBA", photo.size, "white")
                    white.alpha_composite(photo.convert("RGBA"))
                    tile = ImageOps.contain(white.convert("RGB"), (width-6, height-21))
                caption = f'{row["index"]:03d} {row["category"][:17]}'
            else:
                with Image.open(row["parent_path"]) as photo:
                    crop = photo.crop(row["parent_content_ltrb"]).convert("RGB")
                    tile = ImageOps.contain(crop, (width-6, height-21))
                caption = f'{row["index"]:03d} S{row["source_forearm_clothes"]:.2f} H{row["source_high_collar"]:.2f}'
            output.paste(tile, (x+(width-tile.width)//2, y+18))
            pen.text((x+4, y+1), caption, fill="black")
        output.save(PREVIEW / f"{label}-{start//48+1}.jpg", quality=90)


def make_preview(people_path):
    PREVIEW.mkdir(parents=True, exist_ok=True)
    people, dev, restricted = isolated_people()
    seed = read_lines(SEED / "accepted.jsonl")
    protected = restricted + seed + read_lines(NATIVE / "accepted.jsonl")
    jobs, parents = ({r[key] for r in protected} for key in ("job_id", "parent_sha256"))
    hashes = [r["active_phash"] for r in protected]
    portraits = [{**r, "index": i} for i, r in enumerate(base.read_json(people_path))
                 if r["job_id"] not in jobs and r["parent_sha256"] not in parents
                 and not is_near(r["active_phash"], hashes, 8) and r["license"] in PHOTOGRAPH_LICENSES]
    write_json(PREVIEW / "portraits.json", portraits)
    for label, rows in (
        ("sleeve", sorted(portraits, key=lambda r: -r["source_forearm_clothes"] + .50*r["pose_context_risk"])[:96]),
        ("collar", sorted(portraits, key=lambda r: -r["source_high_collar"] + .60*r["pose_context_risk"])[:96]),
        ("print", sorted(portraits, key=lambda r: r["pose_context_risk"] + .20*r["source_high_collar"])[:96]),
    ):
        sheet(label, rows)
    catalog = active_catalog(LIBRARY)
    _, reserved = make_plan(read_lines(Path("artifacts_archive/v60/datasets/teacher-plan.jsonl")), people, catalog)
    buckets = garment_pool(LIBRARY, catalog, reserved | {r["garment_id"] for r in dev})
    used = {r["garment_id"] for r in seed + read_lines(NATIVE / "accepted.jsonl")}
    garment_rows = [{**r, "previously_used": r["garment_id"] in used}
                    for cat, rs in sorted(buckets.items()) if cat != "dress_upper"
                    for r in rs if r["license"] == "CC0-1.0"]
    cloth = [{**r, "index": i} for i, r in enumerate(garment_rows)]
    write_json(PREVIEW / "garments.json", cloth)
    sheet("garment", cloth, cloth=True)
    print(f"Previewed {len(portraits)} legal source options and {len(cloth)} train-only flat lays.", flush=True)


def stage(selection):
    people = {r["index"]: r for r in base.read_json(PREVIEW / "portraits.json")}
    clothes = {r["index"]: r for r in base.read_json(PREVIEW / "garments.json")}
    cases = base.read_json(selection)
    if len(cases) != 80 or Counter(r[0] for r in cases) != QUOTAS:
        raise ValueError("Expected exact V7.1 focus quotas")
    rows = []
    for i, (focus, portrait_id, garment_id, chest_up) in enumerate(cases, 1):
        person, cloth = people[portrait_id], clothes[garment_id]
        sample = digest(f'v71-batch80:{person["person_id"]}:{cloth["garment_id"]}'.encode()).hexdigest()
        name = f"batch-{i:03d}"
        rows.append({**person, "name": name, "focus": focus, "sample_id": sample,
                     "garment_id": cloth["garment_id"], "garment_category": cloth["category"],
                     "garment_path": cloth["path"], "garment_sha256": cloth["sha256"],
                     "garment_source_sha256": cloth["source_sha256"], "garment_phash": cloth["phash"],
                     "garment_license": cloth["license"], "garment_license_url": cloth["license_url"],
                     "garment_source": cloth["source"], "detail_score": cloth["detail_score"],
                     "chest_up_crop": chest_up, "portrait_preview_index": portrait_id, "garment_preview_index": garment_id})
    verification = isolation_check(rows, strict_people=True)
    isolation_check(rows + read_lines(SEED / "accepted.jsonl") + read_lines(NATIVE / "accepted.jsonl"))
    if (BATCH / "candidates.jsonl").exists():
        raise FileExistsError("The pinned batch already exists")
    for row in rows:
        folder = BATCH / row["name"]
        folder.mkdir(parents=True, exist_ok=True)
        parent = Path(row["parent_path"])
        if parent.is_symlink() or sha256(parent) != row["parent_sha256"]:
            raise ValueError(f"Portrait changed: {row['name']}")
        x0, y0, x1, y1 = row["parent_content_ltrb"]
        if row["chest_up_crop"]:
            framing = row["wider_framing"]
            y1 = min(y1, y0 + round(framing["shoulder_y_px"] + 1.08*framing["shoulder_span_px"]))
        with Image.open(parent) as image:
            cropped = image.crop((x0, y0, x1, y1)).convert("RGB")
            cropped.thumbnail((1080, 1080), Image.Resampling.LANCZOS)
        base.save_png(cropped, folder / "wider-source.png")
        copy_checked(LIBRARY / row["garment_path"], folder / "garment.png", row["garment_sha256"])
        row["input_crop_ltrb"] = [x0, y0, x1, y1]
        row["input_size_wh"] = list(cropped.size)
        row["input_files"] = {name: sha256(folder / name) for name in ("wider-source.png", "garment.png")}
    write_jsonl(BATCH / "candidates.jsonl", rows)
    write_json(BATCH / "candidate-summary.json", {**verification, "focus_counts": QUOTAS,
               "categories": dict(Counter(r["garment_category"] for r in rows)),
               "chest_up": sum(r["chest_up_crop"] for r in rows), "visual_input_review": True,
               "manifest_sha256": sha256(BATCH / "candidates.jsonl")})
    print(f"Pinned {len(rows)} train-only pairs.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("preview", "stage"))
    cli.add_argument("--people", type=Path, default=PEOPLE)
    cli.add_argument("--selection", type=Path, default=PREVIEW / "selection.json")
    args = cli.parse_args()
    make_preview(args.people) if args.phase == "preview" else stage(args.selection)
