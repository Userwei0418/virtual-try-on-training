"""Freeze the signed 146-pair Studio release and check its gzip payload end to end."""

import argparse
from collections import Counter
from pathlib import Path
import tarfile

from training.archive import read_lines, sha256, write_json
from training.archive_sense_v71 import EndpointConditions, SHAPES, check_native, checked_files
from training.curate_sense_batch_v71 import isolation_check
from training.eval_studio_v71 import FIXTURES, hydrate, verify_fixtures
from training.evaluate_u1pro_v71 import read_json
from training.fashn_v15 import BASE_SHA256
from training.resume_v60_inputs import write_jsonl
from training.run_sense_batch_v71 import verdict_passed
from training.train_studio_v71 import CanvasDataset
from training.v71_training_data import (ENDPOINT_FILES, LOCK_109_SHA, OUTPUT, RELEASE_146, RELEASE_ARCHIVE,
                                        RELEASE_COUNTS, RELEASE_EXCLUSIONS, RELEASE_LOCK, RELEASE_RECEIPT,
                                        STAGED, WEIGHTS, endpoint_record, hydrate_release)

EXTENSION = Path("artifacts_archive/v71/v71_ext2")
FIRST = tuple(f"v71x-{n:03d}" for n in (1, 3, 4, 5, 7, 9, 11))
NEXT = tuple(f"v71e2-{n:03d}" for n in (1, 30, 38, 46, 53))
SIGNOFF = tuple(f"v71e2-{n:03d}" for n in
                (10, 11, 12, 18, 28, 31, 33, 36, 37, 39, 41, 44, 47, 48, 50, 52, 54, 57, 59, 61, 62, 63))
FLOW = ("batch-009", "batch-036", "batch-062")
EVAL_ARCHIVE = "v71-studio-evaluation.tar.gz"
STAGED_146 = Path(".cache/v71/studio-data-146")


def write_tar(path, assets):
    pending = path.with_suffix(".pending")
    try:
        with tarfile.open(pending, mode="w:gz", compresslevel=3) as output:
            for name, source in sorted(assets.items()):
                output.add(source, arcname=name, recursive=False)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def selected():
    ext = {row["name"]: row for row in read_lines(EXTENSION / "accepted.jsonl")}
    flow = EXTENSION / "flow10"
    candidates = {row["name"]: row for row in read_lines(flow / "candidates.jsonl")}
    decisions = read_json(EXTENSION / "visual-decisions.json")
    index = read_json(EXTENSION / "u1pro-next64-repair/signoff/index.json")
    previously_reviewed = set(index["previous_unreviewed"] + index["recovered"]) - set(RELEASE_EXCLUSIONS)
    unique_flow = read_json(flow / "summary.json")["expansion_reconciliation"]["flow_passes_new_unique"]
    if (set(decisions["approved"]) != set(FIRST + NEXT) or previously_reviewed != set(SIGNOFF)
            or set(FLOW) != set(unique_flow)):
        raise ValueError("The release allowlist differs from the visual review inventory")
    for name in FIRST + NEXT + SIGNOFF + FLOW:
        if name in FLOW:
            folder = flow / name
            row = {**candidates[name], "source_dir": str(folder), "output_dir": str(folder)}
            target = "flow-aligned.png"
        else:
            row = ext[name]
            folder = Path(row["output_dir"])
            target = "u1pro-aligned.png"
        result = read_json(folder / "result.json")
        if (result["name"] != name or not result["passed"] or not verdict_passed(result.get("judge"))
                or result["face_alpha_max"] != 0 or result["mean_keypoint_error_px"] > 4
                or result["max_keypoint_error_px"] > 6.5 or result["rejections"]):
            raise ValueError(f"The selected endpoint failed its recorded QC: {name}")
        digest = result["aligned_sha256"]
        if row.get("teacher_sha256", digest) != digest:
            raise ValueError(f"Selected endpoint hash changed: {name}")
        source_files = checked_files(Path(row["source_dir"]), row["input_files"])
        target_file = checked_files(folder, {target: digest})[target]
        yield {**row, "teacher_sha256": digest, "member_prefix": f"pairs/{name}",
               "shard": RELEASE_ARCHIVE, "supervision": "endpoint_rgb",
               "visual_review_state": "approved", "studio146_source": "flow" if name in FLOW else "u1_pro",
               "studio146_review_sha256": sha256(folder / "result.json"),
               "studio146_target_filename": target}, {**source_files, "u1pro-aligned.png": target_file}


def pack(release, staged):
    baseline = OUTPUT / "training-manifest-109.jsonl"
    if sha256(baseline) != LOCK_109_SHA or sha256(WEIGHTS / "model.safetensors") != BASE_SHA256:
        raise ValueError("The original signed lock or FASHN weights changed")
    old_rows = read_lines(baseline)
    endpoints = endpoint_record(OUTPUT, old_rows)["files"]
    new_rows = list(selected())
    audit = isolation_check(old_rows + [row for row, _ in new_rows])
    assets, hashes = {}, {}
    for row in old_rows:
        prefix = row["member_prefix"]
        if row["supervision"] == "trajectory":
            expected = {name: row["packaged_files"][name] for name in ("garment.png", "trajectory.npz", "fast-condition.npz")}
        else:
            expected = {name: endpoints[f"{prefix}/{name}"] for name in ENDPOINT_FILES}
        assets.update({f"{prefix}/{name}": source for name, source in checked_files(STAGED / prefix, expected).items()})
        hashes.update({f"{prefix}/{name}": digest for name, digest in expected.items()})

    conditioner = None
    encoded = []
    for row, sources in new_rows:
        folder = staged / row["member_prefix"]
        record = folder / "conditions.json"
        if record.is_file():
            metadata = read_json(record)
        else:
            if conditioner is None:
                conditioner = EndpointConditions()
            conditioner.generate(row, sources, folder)
            metadata = read_json(record)
        if metadata["target_sha256"] != row["teacher_sha256"]:
            raise ValueError(f"The staged canvas belongs to a different endpoint: {row['name']}")
        expected = {name: metadata["sha256"][name] for name in ENDPOINT_FILES}
        files = checked_files(folder, expected)
        for name, source in files.items():
            member = f'{row["member_prefix"]}/{name}'
            hashes[member], assets[member] = expected[name], source
        encoded.append({**row, "packaged_files": expected})
        print(f"Encoded {len(encoded)}/37: {row['name']}", flush=True)
    del conditioner

    release.mkdir(parents=True, exist_ok=True)
    extra = release / ".manifest-extension.jsonl"
    write_jsonl(extra, encoded)
    lock = release / RELEASE_LOCK
    lock.write_bytes(baseline.read_bytes() + extra.read_bytes())
    extra.unlink()
    archive = release / RELEASE_ARCHIVE
    write_tar(archive, assets)
    write_json(release / RELEASE_RECEIPT, {
        "archive": archive.name, "sha256": sha256(archive), "bytes": archive.stat().st_size, "files": hashes,
        "baseline_109_sha256": LOCK_109_SHA, "training_manifest_sha256": sha256(lock),
        "base_fashn_sha256": BASE_SHA256, "pairs": audit["pairs"], "by_supervision": RELEASE_COUNTS,
        "heldout_image_reads": 0, "isolation": audit, "approved_extension": FIRST + NEXT + SIGNOFF + FLOW,
        "excluded": list(RELEASE_EXCLUSIONS),
    })
    fixtures = verify_fixtures(FIXTURES)
    evaluation_assets = {name: FIXTURES / name for name in fixtures["files"] | {"fixture-manifest.json": ""}}
    evaluation = release / EVAL_ARCHIVE
    write_tar(evaluation, evaluation_assets)
    write_json(release / "evaluation-transfer.json", {
        "archive": evaluation.name, "sha256": sha256(evaluation), "bytes": evaluation.stat().st_size,
        "manifest_sha256": sha256(FIXTURES / "fixture-manifest.json"), "heldout_image_reads": 0,
        "files": {name: sha256(source) for name, source in evaluation_assets.items()},
    })


def verify(release, staged):
    rows, receipt = hydrate_release(release, staged, WEIGHTS)
    sizes = {}
    for shape in SHAPES:
        dataset = CanvasDataset(staged, shape, receipt["endpoint_file_hashes"])
        for row in rows:
            dataset.load(row)
            if shape == SHAPES[0] and row["supervision"] == "trajectory":
                check_native(staged / row["member_prefix"])
        sizes[f"{shape[0]}x{shape[1]}"] = len(rows)
    fixtures = staged / "dev-fixtures"
    hydrate(fixtures, release)
    lock = verify_fixtures(fixtures)
    if sha256(OUTPUT / "training-manifest-109.jsonl") != LOCK_109_SHA:
        raise ValueError("The original 109-pair lock was modified")
    report = {"training_manifest_sha256": receipt["training_manifest_sha256"],
              "by_supervision": dict(Counter(row["supervision"] for row in rows)), "canvases_by_shape": sizes,
              "canvas_loads": sum(sizes.values()), "dev_fixtures": len(lock["dev_ids"]),
              "hard_fixtures": len(lock["hard_ids"]), "heldout_image_reads": 0}
    write_json(release / "studio-canvas-audit-146.json", report)
    print(report, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("pack", "verify"))
    cli.add_argument("--release", type=Path, default=RELEASE_146)
    cli.add_argument("--staged", type=Path, required=True)
    args = cli.parse_args()
    (pack if args.phase == "pack" else verify)(args.release, args.staged)


if __name__ == "__main__":
    main()
