"""Seal V5.3 known-provenance frames and verify every LFS shard member."""

import argparse
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

import zstandard

from training.archive import read_lines, sha256, write_json
from training.archive_v50 import verify


SOURCE_MANIFEST = Path("datasets/v531_source_manifest.jsonl")
TEACHER_MANIFEST = Path("datasets/v531_teacher_manifest.jsonl")
PAIR_DIRS = (Path("datasets/v531_inputs"), Path("datasets/v531_teacher_pairs"), Path("rejected_qc/v531"))
SHARD_DIR = Path("datasets/v531_shards")
ALLOWED = {"person.png", "pose33.npy", "condition.png", "target.png", "teacher.png", "teacher_raw_roi.png",
           "alpha.png", "final_mask.png", "fashn_pose.png", "pose33_roi.npy", "fabric.png", "logo.png", "erase.png"}


def forbidden(path):
    return any(word in path.as_posix().lower() for word in ("9cbd03bc", "wechat", "user_webcam", "/private/"))


def sealed_records(archive, ledger, part, limit=64):
    rows = read_lines(archive / ledger)
    paths = [Path(row["pair"]) for row in rows]
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate pair directories in {ledger}")
    output = archive / SHARD_DIR
    output.mkdir(parents=True, exist_ok=True)
    for first in range(0, len(rows), limit):
        members = {}
        for row, rel in zip(rows[first:first + limit], paths[first:first + limit], strict=True):
            if rel.parent not in PAIR_DIRS or rel.name != row["sample_id"] or forbidden(rel):
                raise ValueError(f"Unapproved pair directory: {rel}")
            folder = archive / rel
            expected = row.get("files", {"person.png": row["input_sha256"], "pose33.npy": None})
            if {path.name for path in folder.iterdir()} != set(expected):
                raise ValueError(f"Unexpected files in {rel}")
            for name, digest in sorted(expected.items()):
                relative = rel / name
                if name not in ALLOWED or (archive / relative).is_symlink():
                    raise ValueError(f"Unapproved pair member: {relative}")
                measured = sha256(archive / relative)
                if digest is not None and digest != measured:
                    raise ValueError(f"Pair SHA-256 mismatch: {relative}")
                members[relative.as_posix()] = measured
        bundle = output / f"{part}-{first:05d}.tar.zst"
        temp = None
        try:
            with NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as file:
                temp = Path(file.name)
                with zstandard.ZstdCompressor(level=3).stream_writer(file, closefd=False) as stream:
                    with tarfile.open(fileobj=stream, mode="w|") as tar:
                        for name in members:
                            tar.add(archive / name, arcname=name, recursive=False)
            temp.replace(bundle)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        yield bundle.relative_to(archive).as_posix(), {"bytes": bundle.stat().st_size, "sha256": sha256(bundle), "members": members}


def make_manifest(archive):
    files = dict(sealed_records(archive, SOURCE_MANIFEST, "v531-inputs"))
    shards = sorted((archive / "datasets").glob("v531_teacher_manifest-shard-*.jsonl"))
    ledgers = [archive / TEACHER_MANIFEST] if (archive / TEACHER_MANIFEST).is_file() else shards
    for ledger in ledgers:
        files.update(sealed_records(archive, ledger.relative_to(archive), ledger.stem))
    for file in sorted(archive.rglob("*")):
        relative = file.relative_to(archive)
        if (not file.is_file() or file.name in ("MANIFEST.json", ".DS_Store") or file.suffix == ".tmp"
                or any(relative.is_relative_to(directory) for directory in (*PAIR_DIRS, SHARD_DIR))):
            continue
        if relative.parts[0] not in {"datasets", "evaluations", "training_logs", "notebooks", "checkpoints"}:
            raise ValueError(f"Unapproved V5.3 archive path: {relative}")
        if file.is_symlink() or forbidden(relative):
            raise ValueError(f"Unapproved V5.3 archive file: {relative}")
        files[relative.as_posix()] = {"bytes": file.stat().st_size, "sha256": sha256(file)}
    write_json(archive / "MANIFEST.json", {"release": "v531", "files": files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else make_manifest)(args.archive)
