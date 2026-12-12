"""Lock the visually signed V7.1 dataset and hydrate only its approved members."""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256 as digest
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile

from training.archive import read_lines, sha256, write_json
from training.evaluate_u1pro_v71 import read_json
from training.fashn_v15 import BASE_SHA256
from training.resume_v60_inputs import write_jsonl

PACKAGE = Path("artifacts_archive/v71/mac-studio")
OUTPUT = Path("artifacts_archive/v71/checkpoints")
STAGED = Path(".cache/v71/studio-data")
WEIGHTS = Path(".cache/v4-fashn-weights")
DATA_COMMIT = "4553d902e8c3b962ad012169e6feb3b6ebaa79fa"
SOURCE_SHA = "579e13af6ddd617128462ce02b101d3383428c0f40a6a54946baf79e6069fe35"
PACKAGE_SHA = "1ec5d1b02fce38d11db81a4c30c56c30d8f18bacd5d6f8c13974199aa3d468e9"
PUBLISHED_COUNTS = {"trajectory": 48, "endpoint_rgb": 62}
TRAIN_COUNTS = {"trajectory": 48, "endpoint_rgb": 61}
RELEASE_146 = OUTPUT / "studio-146"
LOCK_109_SHA = "bafe9d2813f16b20faf8abb8d9908fb632cb8c9bfef44ff2cf7f8ef12a67506d"
RELEASE_COUNTS = {"trajectory": 48, "endpoint_rgb": 98}
RELEASE_EXCLUSIONS = ("batch-061", "v71e2-020", "v71e2-005", "v71e2-035")
RELEASE_ARCHIVE = "v71-endpoint-canvases-146.tar.gz"
RELEASE_LOCK = "training-manifest-146.jsonl"
RELEASE_RECEIPT = "training-transfer-146.json"


def approved_rows(package=PACKAGE):
    source, manifest = package / "training-manifest.jsonl", package / "MANIFEST.json"
    if sha256(source) != SOURCE_SHA or sha256(manifest) != PACKAGE_SHA:
        raise ValueError("The V7.1 data does not match the signed revision")
    receipt = read_json(manifest)
    if receipt["base_fashn_sha256"] != BASE_SHA256 or receipt["isolation"]["heldout_image_reads"] != 0:
        raise ValueError("Unexpected base FASHN hash or holdout audit")
    original = read_lines(source)
    excluded = [row for row in original if row["name"] == "batch-061"]
    primary = [row for row in original if row["name"] != "batch-061"]
    if (Counter(row["supervision"] for row in original) != PUBLISHED_COUNTS
            or Counter(row["supervision"] for row in primary) != TRAIN_COUNTS
            or len(excluded) != 1 or excluded[0]["supervision"] != "endpoint_rgb"):
        raise ValueError("The training set must contain the exact 109 signed pairs")
    if Counter(row["name"].split("-", 1)[0] for row in primary if row["supervision"] == "endpoint_rgb") != {
            "pilot": 13, "batch": 48}:
        raise ValueError("Expected 13 Pilot seeds and 48 batch endpoints")
    if len({row["name"] for row in primary}) != 109 or any(row["split"] != "train" for row in primary):
        raise ValueError("Duplicate or non-training sample in the lock")
    return primary, receipt


def safe_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or any("\\" in part for part in path.parts):
        raise ValueError(f"Unsafe archive path: {name}")
    return path


@contextmanager
def archive_members(shard):
    if shard.suffix == ".tar":
        with tarfile.open(shard, mode="r|") as archive:
            yield archive
        return
    if shard.suffix == ".gz":
        with tarfile.open(shard, mode="r|gz") as archive:
            yield archive
        return
    decoder = subprocess.Popen(["zstd", "-q", "-d", "-c", str(shard)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=decoder.stdout, mode="r|") as archive:
            yield archive
    finally:
        decoder.stdout.close()
        decoder.wait()
    if decoder.returncode:
        raise ValueError(f"Failed to read {shard.name}")


def extract_verified(shard, expected, root):
    """Hydrate exact regular files and verify bytes before making them visible."""
    root = root.resolve()
    remaining = dict(expected)
    seen = set()
    with archive_members(shard) as archive:
        for member in archive:
            if member.name not in expected:
                continue
            name = safe_relative(member.name)
            if not member.isfile() or member.name in seen:
                raise ValueError(f"Invalid training archive member {member.name}")
            seen.add(member.name)
            target = root.joinpath(*name.parts)
            if not target.resolve().is_relative_to(root) or target.is_symlink():
                raise ValueError(f"Untrusted destination {member.name}")
            digest = remaining.pop(member.name)
            if target.is_file() and sha256(target) == digest:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            pending = target.with_suffix(target.suffix + ".pending")
            pending.unlink(missing_ok=True)
            try:
                with archive.extractfile(member) as source, pending.open("xb") as destination:
                    shutil.copyfileobj(source, destination)
                if sha256(pending) != digest:
                    raise ValueError(f"Invalid bytes for {member.name}")
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
    if remaining:
        raise ValueError(f"Missing members from {shard.name}: {sorted(remaining)[:4]}")


ENDPOINT_FILES = ("fast-endpoint.npz", "native-endpoint.npz")
ENDPOINT_ARCHIVE = "v71-endpoint-canvases.tar.zst"
ENDPOINT_RECEIPT = "endpoint-canvases.json"


def release_lock(release):
    if (release / "reviewed-extension.json").is_file():
        from training.studio_extension_v71 import verify_extension
        return verify_extension(release)
    manifest = release / RELEASE_LOCK
    receipt_path = release / RELEASE_RECEIPT
    receipt = read_json(receipt_path)
    if (receipt["archive"] != RELEASE_ARCHIVE or receipt["training_manifest_sha256"] != sha256(manifest)
            or receipt["baseline_109_sha256"] != LOCK_109_SHA or receipt["base_fashn_sha256"] != BASE_SHA256
            or receipt["heldout_image_reads"] != 0):
        raise ValueError("The 146-pair release does not match its lock")
    with manifest.open("rb") as source:
        if digest(b"".join(source.readline() for _ in range(109))).hexdigest() != LOCK_109_SHA:
            raise ValueError("The signed 109 rows must be byte-identical in the 146-pair release")
    rows = read_lines(manifest)
    names = {row["name"] for row in rows}
    pairs = {(row["parent_sha256"], row["garment_sha256"]) for row in rows}
    if (len(rows) != 146 or len(names) != 146 or len(pairs) != 146 or set(RELEASE_EXCLUSIONS) & names
            or Counter(row["supervision"] for row in rows) != RELEASE_COUNTS or any(row["split"] != "train" for row in rows)):
        raise ValueError("Expected exactly 146 unique train-only examples")
    member_files = {}
    for row in rows:
        prefix = safe_relative(row["member_prefix"])
        if prefix.parts != ("pairs", row["name"]):
            raise ValueError("Unexpected training member root")
        required = ("garment.png", "trajectory.npz", "fast-condition.npz") if row["supervision"] == "trajectory" else ENDPOINT_FILES
        for name in required:
            key = f"{prefix}/{name}"
            expected = receipt["files"][key]
            if name in row["packaged_files"] and expected != row["packaged_files"][name]:
                raise ValueError(f"Unexpected checksum for {key}")
            member_files[key] = expected
    if set(member_files) != receipt["files"].keys():
        raise ValueError("The archive must contain only the training canvases and trajectory garments")
    endpoints = {name: checksum for name, checksum in member_files.items() if name.endswith(ENDPOINT_FILES)}
    return rows, {**receipt, "endpoint_manifest_sha256": sha256(receipt_path), "endpoint_file_hashes": endpoints}


def hydrate_release(release, staged, weights):
    rows, receipt = release_lock(release)
    if sha256(weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("The base weight checksum does not match")
    hydrate_canvases(release, staged, receipt)
    return rows, receipt


def hydrate_canvases(release, staged, receipt):
    archives = [(release / receipt["archive"], receipt["sha256"], receipt["files"])]
    if (release / "reviewed-extension.json").is_file() or receipt.get("dry_run") is True:
        archives.insert(0, (receipt["baseline_archive"], receipt["baseline_hash"], receipt["baseline_files"]))
    if "extra_archive" in receipt:
        archives.append((receipt["extra_archive"], receipt["extra_hash"],receipt["extra_files"]))
    for archive, checksum, _ in archives:
        if sha256(archive) != checksum:
            raise ValueError(f"Archive checksum mismatch: {archive.name}")
    for archive, _, files in archives:
        extract_verified(archive, files, staged)


def endpoint_bundle(package, output, cache):
    """Add the missing pre-encoded canvases without changing the signed 109 rows."""
    from training.archive_sense_v71 import SHAPES, compressed_archive, load_sample

    rows, _ = approved_rows(package)
    entries, assets = {}, {}
    for row in rows:
        if row["supervision"] != "endpoint_rgb":
            continue
        folder = cache / row["name"]
        receipt = read_json(folder / "conditions.json")
        if (receipt["target_sha256"] != row["teacher_sha256"]
                or sha256(folder / "conditions.json") != row["packaged_files"]["conditions.json"]):
            raise ValueError(f"Endpoint-cache provenance mismatch: {row['name']}")
        for shape in SHAPES:
            load_sample(cache, {**row, "member_prefix": row["name"]}, shape)
        for filename in ENDPOINT_FILES:
            path = folder / filename
            member = f"{row['member_prefix']}/{filename}"
            entries[member], assets[member] = sha256(path), path
    output.mkdir(parents=True, exist_ok=True)
    archive = output / ENDPOINT_ARCHIVE
    pending = archive.with_suffix(".tmp")
    with compressed_archive(pending) as tar:
        for member, path in sorted(assets.items()):
            info = tarfile.TarInfo(member)
            info.size = path.stat().st_size
            with path.open("rb") as source:
                tar.addfile(info, source)
    pending.replace(archive)
    write_json(output / ENDPOINT_RECEIPT, {"source_manifest_sha256": SOURCE_SHA, "total_endpoint_pairs": len(entries)//2,
               "archive": ENDPOINT_ARCHIVE, "sha256": sha256(archive), "files": entries, "heldout_image_reads": 0})
    print(f"Packed {len(entries)} missing endpoint canvases.", flush=True)


def endpoint_record(output, rows):
    receipt = read_json(output / ENDPOINT_RECEIPT)
    expected = {f"{row['member_prefix']}/{name}" for row in rows if row["supervision"] == "endpoint_rgb"
                for name in ENDPOINT_FILES}
    if (receipt["archive"] != ENDPOINT_ARCHIVE or receipt["source_manifest_sha256"] != SOURCE_SHA
            or receipt["total_endpoint_pairs"] != TRAIN_COUNTS["endpoint_rgb"] or receipt["heldout_image_reads"] != 0
            or set(receipt["files"]) != expected):
        raise ValueError("The endpoint bundle does not match the signed examples")
    return receipt

def locked_data(package, output, staged, weights, *, hydrate=True):
    rows, receipt = approved_rows(package)
    weight = weights / "model.safetensors"
    if sha256(weight) != receipt["base_fashn_sha256"]:
        raise ValueError("Base FASHN weight SHA-256 does not match the signed package")
    checks = {}
    for row in rows:
        prefix = safe_relative(row["member_prefix"])
        if prefix.parts != ("pairs", row["name"]):
            raise ValueError("Unexpected training member root")
        shard = row["shard"]
        members = checks.setdefault(shard, {})
        members.update({f"{prefix}/{safe_relative(name)}": digest for name, digest in row["packaged_files"].items()})
    if hydrate:
        for relative, expected in sorted(checks.items()):
            path = package.joinpath(*safe_relative(relative).parts)
            checksum = receipt["files"][relative]
            if path.stat().st_size != checksum["bytes"] or sha256(path) != checksum["sha256"]:
                raise ValueError(f"Missing or changed LFS shard {relative}")
            extract_verified(path, expected, staged)
        endpoint = endpoint_record(output, rows)
        supplement = output / ENDPOINT_ARCHIVE
        if sha256(supplement) != endpoint["sha256"]:
            raise ValueError("The endpoint canvas archive checksum does not match")
        extract_verified(supplement, endpoint["files"], staged)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "training-manifest-109.jsonl"
    write_jsonl(lock, rows)
    file_count = sum(len(item) for item in checks.values())
    summary = {"data_commit": DATA_COMMIT, "source_manifest_sha256": SOURCE_SHA,
               "training_manifest_sha256": sha256(lock),
               "base_fashn_sha256": receipt["base_fashn_sha256"], "excluded": ["batch-061"],
               "pairs": len(rows), "by_supervision": TRAIN_COUNTS, "endpoint_seed_count": 13,
               "endpoint_batch_count": 48, "heldout_image_reads": 0,
               "verified_training_members": file_count if hydrate else 0}
    if hydrate:
        summary["endpoint_manifest_sha256"] = sha256(output / ENDPOINT_RECEIPT)
        summary["endpoint_canvas_files"] = len(endpoint["files"])
        summary["verified_training_members"] += summary["endpoint_canvas_files"]
    filename = "training-data-verified.json" if hydrate else "training-data-lock.json"
    write_json(output / filename, summary)
    print(f"Locked {len(rows)} examples; {summary['verified_training_members']} hydrated files verified.", flush=True)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name, value in {"package": PACKAGE, "output": OUTPUT, "staged": STAGED, "weights": WEIGHTS}.items():
        cli.add_argument(f"--{name}", type=Path, default=value)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--lock-only", action="store_true")
    modes.add_argument("--pack-endpoints", action="store_true")
    cli.add_argument("--endpoint-cache", type=Path, default=Path(".cache/v71/batch80/endpoint"))
    args = cli.parse_args()
    if args.pack_endpoints:
        endpoint_bundle(args.package, args.output, args.endpoint_cache)
    else:
        locked_data(args.package, args.output, args.staged, args.weights, hydrate=not args.lock_only)


if __name__ == "__main__":
    main()
