"""Create or check a content-addressed inventory for the project archive."""
import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = Path("artifacts_archive")
SEED = 20261205
NOTEBOOKS = {
    "occlusion": "https://colab.research.google.com/drive/1nfjZpmQGlqPtUqgVkeDSX3v0lETrOa_8",
    "fashn_l4": "https://colab.research.google.com/drive/1sh93C-MBvR3K_chZUiWumJG6NF6IdIAk",
    "student": "https://colab.research.google.com/drive/1t-o3onurVg_ulkz2Fhpb-0R5oaLa2ybs",
}


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    target = path.with_suffix(path.suffix + ".tmp")
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(target, path)


def append_record(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def inventory(directory):
    manifest = directory / "MANIFEST.json"
    environment = directory / "training_logs/environment.json"
    files = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        expanded_pair = relative.is_relative_to("datasets/teacher_pairs")
        expanded_reject = relative.is_relative_to("datasets/rejected_qc") and len(relative.parts) > 3
        if (path.is_file() and path != manifest and not path.name.endswith(".tmp")
                and path.name != ".DS_Store" and not expanded_pair and not expanded_reject):
            files[relative.as_posix()] = {
                "bytes": path.stat().st_size, "sha256": sha256(path),
            }
    return {
        "schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "notebooks": NOTEBOOKS, "environment": json.loads(environment.read_text()) if environment.is_file() else None,
        "files": files,
    }


def verify(directory, manifest):
    expected = json.loads(manifest.read_text())["files"]
    for name, info in expected.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != info["bytes"] or sha256(path) != info["sha256"]:
            raise ValueError(f"Missing or changed: {name}")
    return len(expected)


def restore_sources(directory):
    """Restore byte-exact, Git-ignored frame directories from the LFS archives."""
    manifest = directory / "MANIFEST.json"
    expected = json.loads(manifest.read_text())["files"]
    sources = directory / "datasets/sources"
    for package, target in (
        ("cc0-source-frames.zip", "cc0_frames"),
        ("temporal-source-frames.zip", "temporal_90f"),
        ("v11-source-frames.zip", "v11_source_frames"),
        ("temporal-perspective-frames.zip", "temporal_persp_90f"),
    ):
        bundle = sources / package
        parent = sources / target
        prefix = parent.relative_to(directory).as_posix() + "/"
        key = bundle.relative_to(directory).as_posix()
        if key not in expected:
            continue
        bundle_entry = expected[key]
        if bundle.stat().st_size != bundle_entry["bytes"] or sha256(bundle) != bundle_entry["sha256"]:
            raise ValueError(f"Missing or changed source package: {bundle}")
        members = {name[len(prefix):]: info for name, info in expected.items() if name.startswith(prefix)}
        with ZipFile(bundle) as packed:
            names = packed.namelist()
            if len(names) != len(members) or set(names) != set(members):
                raise ValueError(f"Unexpected files in {bundle}")
            parent.mkdir(parents=True, exist_ok=True)
            for name, entry in members.items():
                if Path(name).name != name or name in {".", ".."}:
                    raise ValueError(f"Invalid source filename: {name}")
                destination = parent / name
                if destination.exists():
                    if destination.stat().st_size != entry["bytes"] or sha256(destination) != entry["sha256"]:
                        raise ValueError(f"Source file changed: {destination}")
                    continue
                temporary = destination.with_suffix(destination.suffix + ".tmp")
                try:
                    with packed.open(name) as source, temporary.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    if temporary.stat().st_size != entry["bytes"] or sha256(temporary) != entry["sha256"]:
                        raise ValueError(f"Restored source hash mismatch: {name}")
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
    return verify(directory, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--verify", type=Path)
    operation.add_argument("--restore-sources", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(f"Verified {verify(args.archive, args.verify)} files")
    elif args.restore_sources:
        print(f"Restored source frames and verified {restore_sources(args.archive)} files")
    else:
        write_json(args.archive / "MANIFEST.json", inventory(args.archive))
