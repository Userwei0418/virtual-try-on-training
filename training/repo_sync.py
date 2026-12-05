"""Publish resumable LFS snapshots to one run branch and restore Teacher records."""
import argparse
from hashlib import sha256 as sha256_bytes
from pathlib import Path
import subprocess
import tarfile
from time import sleep

from training.archive import append_record, inventory, read_lines, restore_sources, sha256, write_json
from training.source_pool import IDENTIFIER

SHARD_INDEX = "teacher_shards/index.jsonl"


def add_teacher_shard(archive):
    import zstandard

    datasets = archive / "datasets"
    index = datasets / SHARD_INDEX
    indexed = {sample for entry in read_lines(index) for sample in entry["samples"]}
    pending = {
        row["sample_id"]: row for row in read_lines(datasets / "dataset_manifest.jsonl")
        if row.get("teacher_revision") and row["split"] in {"train", "val", "blind_video_test"}
        and row.get("source_kind") in {"imagegen_photo", "licensed_photo", "perspective_cg", "flow_photoreal"}
        and row["sample_id"] not in indexed
    }
    if not pending:
        return
    index.parent.mkdir(exist_ok=True)
    shard = index.parent / f"batch-{len(read_lines(index)) + 1:05}.tar.zst"
    temporary = shard.with_suffix(".zst.tmp")
    folders = []
    for sample, row in sorted(pending.items()):
        if not IDENTIFIER.fullmatch(sample):
            raise ValueError(f"Invalid Teacher ID: {sample}")
        folder = datasets / ("teacher_pairs" if row["accepted"] else "rejected_qc") / sample
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        folders.append(folder)
    members = {}
    with temporary.open("wb") as destination:
        with zstandard.ZstdCompressor(level=4, threads=2).stream_writer(
            destination, closefd=False
        ) as compressed, tarfile.open(fileobj=compressed, mode="w|") as packed:
            for folder in folders:
                for file in sorted(folder.iterdir()):
                    if file.is_file():
                        name = file.relative_to(datasets).as_posix()
                        members[name] = {"sha256": sha256(file), "bytes": file.stat().st_size}
                        packed.add(file, arcname=name, recursive=False)
    temporary.replace(shard)
    append_record(index, {"file": shard.name, "sha256": sha256(shard), "samples": sorted(pending),
                          "members": members})


def seal_teacher_pairs(archive):
    import zstandard

    datasets = archive / "datasets"
    bundle = datasets / "teacher_pairs.tar.zst"
    if bundle.is_file():
        return
    temporary = bundle.with_suffix(".zst.tmp")
    with temporary.open("wb") as destination:
        with zstandard.ZstdCompressor(level=5, threads=4).stream_writer(
            destination, closefd=False
        ) as compressed, tarfile.open(fileobj=compressed, mode="w|") as packed:
            for folder in sorted((datasets / "teacher_pairs").iterdir()):
                if folder.is_dir():
                    packed.add(folder, arcname=folder.name)
    temporary.replace(bundle)


def restore_teacher_shards(archive):
    import zstandard

    datasets = archive / "datasets"
    index = datasets / SHARD_INDEX
    restored = set()
    for entry in read_lines(index):
        path = index.parent / entry["file"]
        if path.parent != index.parent or sha256(path) != entry["sha256"]:
            raise ValueError(f"Teacher shard hash mismatch: {path.name}")
        expected = set(entry["samples"])
        actual = set()
        actual_files = set()
        if expected & restored:
            raise ValueError(f"Duplicate Teacher samples in {path.name}")
        with path.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as packed:
                for member in packed:
                    relative = Path(member.name)
                    if (not member.isfile() or len(relative.parts) != 3
                            or relative.parts[0] not in {"teacher_pairs", "rejected_qc"}
                            or relative.parts[1] not in expected or relative.name in {"..", "."}):
                        raise ValueError(f"Invalid Teacher archive entry: {member.name}")
                    actual.add(relative.parts[1])
                    data = packed.extractfile(member).read()
                    metadata = entry["members"].get(member.name)
                    if (metadata is None or member.name in actual_files or len(data) != metadata["bytes"]
                            or sha256_bytes(data).hexdigest() != metadata["sha256"]):
                        raise ValueError(f"Teacher file hash mismatch: {member.name}")
                    actual_files.add(member.name)
                    target = datasets / relative
                    if not target.resolve().is_relative_to(datasets.resolve()):
                        raise ValueError(f"Teacher archive entry escapes dataset root: {member.name}")
                    if target.exists():
                        if target.read_bytes() != data:
                            raise ValueError(f"Unpacked Teacher file differs from LFS shard: {target}")
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        temporary = target.with_suffix(target.suffix + ".tmp")
                        temporary.write_bytes(data)
                        temporary.replace(target)
        if actual != expected or actual_files != set(entry["members"]):
            raise ValueError(f"Missing Teacher samples in {path.name}: {sorted(expected - actual)}")
        restored.update(actual)
    return len(restored)


class ArchivePublisher:
    def __init__(self, archive, branch):
        self.archive = archive.resolve()
        self.repository = self.archive.parent if self.archive.name != "v20" else self.archive.parent.parent
        self.branch = branch
        if branch:
            current = self.git("branch", "--show-current", capture=True).stdout.strip()
            prefix = "runs/v20-" if self.archive.name == "v20" else "runs/v11-"
            if not branch.startswith(prefix) or current != branch:
                raise ValueError(f"Expected a checked-out {prefix} branch, got {current}")

    def git(self, *args, capture=False, check=True):
        return subprocess.run(["git", "-C", str(self.repository), *args],
                              check=check, capture_output=capture, text=True)

    def publish(self, label):
        add_teacher_shard(self.archive)
        write_json(self.archive / "MANIFEST.json", inventory(self.archive))
        if not self.branch:
            return
        self.git("add", "--", str(self.archive))
        changed = self.git("diff", "--cached", "--quiet", check=False)
        if changed.returncode not in (0, 1):
            changed.check_returncode()
        if changed.returncode == 1:
            self.git("commit", "-m", label, "--", str(self.archive))
        for delay in (4, 8, 0):
            pushed = self.git("push", "origin", f"HEAD:refs/heads/{self.branch}", check=False)
            if not pushed.returncode:
                return
            if not delay:
                pushed.check_returncode()
            sleep(delay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive"))
    args = parser.parse_args()
    files = restore_sources(args.archive)
    pairs = restore_teacher_shards(args.archive)
    print(f"Verified {files} archived files and restored {pairs} QC-audited Teacher records")
