"""Create or check a content-addressed inventory for the project archive."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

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
        if path.is_file() and path != manifest and not path.name.endswith(".tmp"):
            files[path.relative_to(directory).as_posix()] = {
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(f"Verified {verify(args.archive, args.verify)} files")
    else:
        write_json(args.archive / "MANIFEST.json", inventory(args.archive))
