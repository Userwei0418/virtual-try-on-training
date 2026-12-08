"""Seal V5.0 source and Teacher shards without including other project footage."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

import zstandard

from training.archive import read_lines, sha256, write_json
from training.prepare_webcam_v50 import RECORDS
from training.teacher_v50 import MANIFEST


PAIR_DIRS = (Path("datasets/inputs"), Path("datasets/teacher_pairs"), Path("rejected_qc"))
FIELDS = frozenset(("person.png", "teacher.png", "fashn_pose.png", "pose33.npy", "parse6.npz",
                   "fabric.png", "hull.png", "fg.png", "erase.png", "logo.png"))


def pack_pairs(root, rows, prefix, chunk_size=128):
    output = root / "datasets/shards"
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    for index in range(0, len(rows), chunk_size):
        chunk = rows[index:index + chunk_size]
        bundle = output / f"{prefix}-{index:05d}.tar.zst"
        members = {}
        for row in chunk:
            path = Path(row["pair"])
            if path.parent not in PAIR_DIRS or path.name != row["sample_id"]:
                raise ValueError(f"Unexpected V5 pair path: {path}")
            for file in sorted((root / path).iterdir()):
                if file.is_symlink() or file.name not in FIELDS:
                    raise ValueError(f"Unexpected pair member: {file}")
                members[file.relative_to(root).as_posix()] = sha256(file)
        tempfile = None
        try:
            with NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as handle:
                tempfile = Path(handle.name)
                with zstandard.ZstdCompressor(level=3).stream_writer(handle, closefd=False) as compressed:
                    with tarfile.open(fileobj=compressed, mode="w|") as archive:
                        for member in members:
                            archive.add(root / member, arcname=member, recursive=False)
            tempfile.replace(bundle)
        finally:
            if tempfile is not None:
                tempfile.unlink(missing_ok=True)
        result[bundle.relative_to(root).as_posix()] = {"sha256": sha256(bundle), "bytes": bundle.stat().st_size,
                                                      "members": members}
    return result


def make_manifest(root):
    data = {}
    for ledger, label in ((RECORDS, "native-inputs"), (MANIFEST, "teacher-pairs-and-rejections")):
        data.update(pack_pairs(root, read_lines(root / ledger), label))
    for candidate in sorted(root.rglob("*")):
        path = candidate.relative_to(root)
        if (not candidate.is_file() or path.name == "MANIFEST.json" or candidate.is_symlink()
                or any(path.is_relative_to(folder) for folder in PAIR_DIRS) or path.as_posix() in data):
            continue
        if path.is_relative_to("datasets/shards"):
            continue
        if path.parts[0] not in ("datasets", "checkpoints", "notebooks", "evaluations", "training_logs"):
            raise ValueError(f"Unexpected archive item: {path}")
        if any(word in path.as_posix().lower() for word in ("9cbd03bc", "wechat", "user_webcam", "/private/")):
            raise ValueError(f"Personal recording must stay outside the publication archive: {path}")
        data[path.as_posix()] = {"sha256": sha256(candidate), "bytes": candidate.stat().st_size}
    write_json(root / "MANIFEST.json", {"release": "v50", "files": data})


def verify(root):
    manifest = json.loads((root / "MANIFEST.json").read_text())
    member_count = 0
    for name, entry in manifest["files"].items():
        file = root / name
        if file.stat().st_size != entry["bytes"] or sha256(file) != entry["sha256"]:
            raise ValueError(f"Archive SHA-256 mismatch: {name}")
        if "members" not in entry:
            continue
        found = {}
        with file.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as decoded:
            with tarfile.open(fileobj=decoded, mode="r|") as archive:
                for member in archive:
                    if not member.isfile() or member.name in found or member.name not in entry["members"]:
                        raise ValueError(f"Unexpected archive member: {name}/{member.name}")
                    with archive.extractfile(member) as payload:
                        found[member.name] = file_digest(payload, "sha256").hexdigest()
        if found != entry["members"]:
            raise ValueError(f"Archive member SHA-256 mismatch: {name}")
        member_count += len(found)
    print(f"Verified {len(manifest['files'])} files and {member_count} bundle members", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, default=Path("artifacts_archive/v50"), nargs="?")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else make_manifest)(args.archive)
