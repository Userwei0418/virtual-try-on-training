"""Assemble and validate V1.1 camera sources, before spending GPU time."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image, ImageOps

from training.archive import append_record, read_lines, sha256, write_json
from training.coordinates import crop_box

PHOTO = {"imagegen_photo", "licensed_photo"}
CG = "perspective_cg"
LEGACY = "deprecated_ortho_cg"
SOURCE_BUNDLE = "v11-source-frames.zip"
SIZE = (576, 864)
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]+")


def asset_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Source path leaves its root: {name}")
    return path


def visual_signature(path):
    with Image.open(path) as image:
        small = ImageOps.fit(image.convert("L"), (9, 8), method=Image.Resampling.LANCZOS)
        pixels = np.array(small)
    return int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "big")


def validate_candidates(source, blind):
    rows = read_lines(source / "source_pool.jsonl")
    blind_rows = read_lines(blind / "blind_sources.jsonl")
    if len(blind_rows) != 6:
        raise ValueError("The six held-out input records are required")
    blind_hashes = {sha256(asset_path(blind, row["file"])) for row in blind_rows}
    blind_signatures = {visual_signature(asset_path(blind, row["file"])) for row in blind_rows}
    blind_ids = {row["identity"] for row in blind_rows}
    samples, hashes = set(), set()
    splits = {}
    counts = Counter()
    photo_ids = set()
    generated_ids = set()
    for row in rows:
        sample, identity, split = row["sample_id"], row["identity"], row["split"]
        if not IDENTIFIER.fullmatch(sample) or sample in samples or identity in blind_ids:
            raise ValueError(f"Duplicate sample or held-out identity in source: {sample}")
        if split not in {"train", "val"} or splits.setdefault(identity, split) != split:
            raise ValueError(f"Identity split violation: {identity}")
        path = asset_path(source, row["file"])
        digest = sha256(path)
        signature = visual_signature(path)
        looks_held_out = any((signature ^ value).bit_count() <= 2 for value in blind_signatures)
        if (digest in hashes or digest in blind_hashes or digest != row["input_sha256"]
                or row.get("source_sha256") in blind_hashes or looks_held_out):
            raise ValueError(f"Duplicate, held-out or modified source frame: {sample}")
        kind = row["source_kind"]
        if kind in PHOTO:
            if kind == "licensed_photo" and row["license"] not in {"CC0-1.0", "Apache-2.0"}:
                raise ValueError(f"Unsupported photo license: {sample}")
            photo_ids.add(identity)
            if kind == "imagegen_photo":
                generated_ids.add(identity)
            counts[kind] += 1
            counts["photo"] += 1
        elif kind == CG and row.get("camera_projection") == "PERSP":
            counts["perspective_cg"] += 1
        else:
            raise ValueError(f"Unsupported source kind: {sample}")
        counts[split] += 1
        samples.add(sample)
        hashes.add(digest)
    if not (600 <= len(rows) <= 1000 and counts["photo"] >= 420
            and counts["photo"] * 10 >= len(rows) * 7 and 25 <= len(generated_ids) <= 35
            and counts["licensed_photo"]
            and counts["train"] and counts["val"]):
        raise ValueError(f"V1.1 source gate: {len(rows)} base frames, {counts['photo']} photoreal, "
                         f"{len(generated_ids)} fictional identities, {counts['licensed_photo']} licensed photos, "
                         f"{counts['val']} validation frames")
    return rows


def pack_directory(folder, destination):
    temporary = destination.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as bundle:
        for file in sorted(folder.iterdir()):
            if file.is_file():
                bundle.write(file, file.name)
    temporary.replace(destination)


def archive_contact_sheets(contacts, provenance):
    catalog = read_lines(contacts / "contact_sheets.jsonl")
    existing = sorted(provenance.glob("imagegen_contact_sheets_v11*.zip"))
    known_files = set()
    for package in existing:
        with ZipFile(package) as bundle:
            known_files.update(bundle.namelist())
    additions = [row for row in catalog if row["file"] not in known_files]
    for chunk_start in range(0, len(additions), 12):
        chunk = additions[chunk_start:chunk_start + 12]
        number = len(existing) + chunk_start // 12 + 1
        target = provenance / f"imagegen_contact_sheets_v11_part{number:03}.zip"
        temporary = target.with_suffix(".zip.tmp")
        with ZipFile(temporary, "w", ZIP_STORED) as bundle:
            for row in chunk:
                bundle.write(asset_path(contacts, row["file"]), row["file"])
            bundle.writestr("contact_sheets.jsonl", "".join(json.dumps(row) + "\n" for row in chunk))
        temporary.replace(target)


def prepare(archive, contacts, perspective, licensed=None):
    from training.teacher_factory import PoseReader

    datasets = archive / "datasets"
    sources = datasets / "sources"
    blind = datasets / "blind_test_6"
    output = sources / "v11_source_frames"
    output.mkdir(exist_ok=True, parents=True)
    reader = PoseReader()
    rows = []
    failures = []

    def add(row, image):
        sample = row["sample_id"]
        if not IDENTIFIER.fullmatch(sample) or any(prior["sample_id"] == sample for prior in rows):
            raise ValueError(f"Invalid or duplicate source identifier: {sample}")
        file = output / f"{sample}.jpg"
        rgb = ImageOps.fit(image.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)
        # Inspect the stored JPEG so the useful landmarks are tied to the exact training bytes.
        rgb.save(file, quality=95, subsampling=0)
        with Image.open(file) as encoded:
            pose = reader(np.array(encoded.convert("RGB")))
        box = None if pose is None else crop_box(pose, *SIZE)
        record = {**row, "file": file.name, "input_sha256": sha256(file),
                  "pose_33": None if pose is None else pose.tolist(), "crop_xywh": box}
        if box is None:
            failures.append({**record, "source_qc": "pose_or_crop_missing"})
            file.unlink()
        else:
            rows.append({**record, "source_qc": "passed"})

    for sheet in read_lines(contacts / "contact_sheets.jsonl"):
        path = asset_path(contacts, sheet["file"])
        digest = sha256(path)
        with Image.open(path) as raw:
            width, height = raw.size
            columns, lines = sheet.get("grid", [2, 2])
            if columns * lines not in (3, 4):
                raise ValueError(f"Expected a 3- or 4-panel contact sheet: {path.name}")
            for panel in range(columns * lines):
                x, y = panel % columns, panel // columns
                box = (width * x // columns, height * y // lines,
                       width * (x + 1) // columns, height * (y + 1) // lines)
                if panel in sheet.get("excluded_panels", []):
                    failures.append({"sheet": path.name, "panel": panel, "source_qc": "manual_exclusion"})
                    continue
                row = {"sample_id": f"{sheet['sheet_id']}_{panel:02d}", "identity": sheet["identity"],
                       "split": sheet["split"], "source_kind": "imagegen_photo", "source": "Built-in ImageGen",
                       "license": "Project synthetic imagery", "source_sha256": digest,
                       "contact_sheet": path.name, "panel_xyxy": box, "prompt": sheet["prompt"]}
                add(row, raw.crop(box))

    for directory in filter(None, (licensed, perspective)):
        for row in read_lines(directory / "source_pool.jsonl"):
            if row["source_kind"] == "licensed_photo":
                if row["license"] not in {"CC0-1.0", "Apache-2.0"} or not row.get("license_url"):
                    raise ValueError(f"Missing verified license for {row['sample_id']}")
            elif row["source_kind"] != CG or row.get("camera_projection") != "PERSP":
                raise ValueError(f"Unexpected supplemental source: {row['sample_id']}")
            original = asset_path(directory, row["file"])
            with Image.open(original) as image:
                add({**row, "source_sha256": sha256(original)}, image)

    photo_rows = [row for row in rows if row["source_kind"] in PHOTO]
    cg_budget = len(photo_rows) * 3 // 7
    cg_rows = [row for row in rows if row["source_kind"] == CG]
    cg_rows.sort(key=lambda row: (row["sample_id"].rsplit("_", 1)[-1], row["sample_id"]))
    dropped = cg_rows[cg_budget:]
    for row in dropped:
        (output / row["file"]).unlink()
    rows = photo_rows + cg_rows[:cg_budget]

    index = output / "source_pool.jsonl"
    temporary = index.with_suffix(".jsonl.tmp")
    temporary.unlink(missing_ok=True)
    for row in rows:
        append_record(temporary, row)
    if temporary.exists():
        temporary.replace(index)
    else:
        index.write_text("")
    expected_names = {"source_pool.jsonl", *(row["file"] for row in rows)}
    for file in output.glob("*.jpg"):
        if file.name not in expected_names:
            file.unlink()

    report = {"active_base_frames": len(rows), "photoreal_base_frames": len(photo_rows),
              "photoreal_identities": len({row["identity"] for row in photo_rows}),
              "licensed_photos": sum(row["source_kind"] == "licensed_photo" for row in photo_rows),
              "perspective_cg": len(rows) - len(photo_rows), "candidate_source_qc_rejects": failures,
              "cg_left_out_by_mix": len(dropped)}
    try:
        validate_candidates(output, blind)
    except ValueError as error:
        report["ready"] = False
        report["gate"] = str(error)
    else:
        report["ready"] = True
    write_json(archive / "training_logs/source_pool_v11_summary.json", report)
    if rows:
        pack_directory(output, sources / SOURCE_BUNDLE)
    archive_contact_sheets(contacts, sources / "provenance")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive"))
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--perspective", type=Path)
    parser.add_argument("--licensed", type=Path)
    args = parser.parse_args()
    summary = prepare(args.archive, args.contacts, args.perspective, args.licensed)
    print({key: value for key, value in summary.items() if key != "candidate_source_qc_rejects"})
    raise SystemExit(0 if summary["ready"] else 1)
