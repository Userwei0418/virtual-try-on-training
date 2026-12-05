"""Verify and register Flow clips as grouped V2.0 source candidates."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from training.archive import read_lines, sha256, write_json
from training.source_pool import IDENTIFIER, asset_path, visual_signature

ROOT = Path("artifacts_archive")
FLOW_KIND = "flow_photoreal"


def register(root):
    assets = root / "datasets/flow_v12_assets"
    catalog = assets / "ASSET_CATALOG.jsonl"
    summary = json.loads((assets / "SUMMARY.json").read_text())
    archive = assets / "flow-v12-frames.zip"
    blind = root / "datasets/blind_test_6"
    references = read_lines(blind / "blind_sources.jsonl")
    if len(references) != 6:
        raise ValueError("V2.0 requires the six original blind images")
    blind_paths = [asset_path(blind, row["file"]) for row in references]
    forbidden_hashes = {sha256(file) for file in blind_paths}
    forbidden_signatures = {visual_signature(file) for file in blind_paths}
    groups, samples, seen_hashes = {}, set(), {}
    rows = []
    if sha256(archive) != summary["bundle_sha256"] or archive.stat().st_size != summary["bundle_bytes"]:
        raise ValueError("Flow bundle does not match the supplied SHA-256")
    with ZipFile(archive) as packed:
        expected = {"ASSET_CATALOG.jsonl"}
        if packed.read("ASSET_CATALOG.jsonl") != catalog.read_bytes():
            raise ValueError("Flow bundle catalog differs")
        for job in read_lines(catalog):
            # The supplied catalog names each independent generation in asset_id.
            job_id = job.get("job_id") or job["asset_id"]
            split = job["split"]
            if not IDENTIFIER.fullmatch(job_id) or split not in {"train", "val", "blind_video_test"}:
                raise ValueError(f"Invalid Flow source assignment for {job_id}")
            if groups.setdefault(job_id, split) != split:
                raise ValueError(f"Clip crosses the split boundary: {job_id}")
            raw = asset_path(assets, job["raw_file"])
            if sha256(raw) != job["raw_sha256"] or raw.stat().st_size != job["raw_bytes"]:
                raise ValueError(f"Modified Flow source: {raw}")
            if len(job["extracted_frames"]) != job["extracted_frame_count"]:
                raise ValueError(f"Wrong frame count for {job_id}")
            for frame in job["extracted_frames"]:
                filename = frame["file"]
                path = asset_path(assets / "extracted_frames_576x864", filename)
                sample = path.stem
                digest = sha256(path)
                signature = visual_signature(path)
                if Path(filename).name != filename or not IDENTIFIER.fullmatch(sample) or sample in samples:
                    raise ValueError(f"Invalid or duplicate Flow frame: {filename}")
                if digest in forbidden_hashes or any((signature ^ val).bit_count() <= 2 for val in forbidden_signatures):
                    raise ValueError(f"Flow frame overlaps a strict blind image: {sample}")
                if seen_hashes.setdefault(digest, split) != split:
                    raise ValueError(f"Duplicate Flow frame crosses splits: {sample}")
                with Image.open(path) as image:
                    if image.size != (576, 864):
                        raise ValueError(f"Unexpected Flow frame size: {sample}")
                member = f"frames/{filename}"
                if digest != frame["sha256"] or hashlib.sha256(packed.read(member)).hexdigest() != digest:
                    raise ValueError(f"Flow frame checksum mismatch: {sample}")
                expected.add(member)
                samples.add(sample)
                rows.append({
                    "sample_id": sample, "file": filename, "job_id": job_id, "identity": job_id,
                    "source_kind": FLOW_KIND, "source": job["generator"], "license": job["license"],
                    "split": split, "input_sha256": digest, "source_sha256": job["raw_sha256"],
                    "category": job["category"], "frame_index": frame.get("frame_index", frame.get("panel")),
                })
        if len(expected) != len(packed.namelist()) or set(packed.namelist()) != expected:
            raise ValueError("Unexpected Flow bundle members")
    if len(rows) != 504 or len(groups) != summary["total_curated_assets"]:
        raise ValueError(f"Unexpected curated Flow totals: {len(rows)} frames, {len(groups)} jobs")
    return rows


def write_registry(root):
    rows = register(root)
    target = root / "v20/datasets"
    target.mkdir(parents=True, exist_ok=True)
    path = target / "flow_source_pool.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    write_json(target / "flow_source_pool_summary.json", {
        "frames": len(rows), "job_groups": len({row["job_id"] for row in rows}),
        "splits": dict(Counter(row["split"] for row in rows)),
        "catalog_sha256": sha256(root / "datasets/flow_v12_assets/ASSET_CATALOG.jsonl"),
    })


if __name__ == "__main__":
    write_registry(ROOT)
