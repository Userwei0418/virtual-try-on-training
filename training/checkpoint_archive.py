"""Store an exact checkpoint in independently verifiable Git LFS parts."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import zstandard

from training.archive import sha256, write_json

PART_BYTES = 22 * 2**20


def pack(source, destination):
    digest = hashlib.sha256()
    compressor = zstandard.ZstdCompressor(level=3)
    parts = []
    with source.open("rb") as stream:
        destination.mkdir(parents=True)
        while data := stream.read(PART_BYTES):
            digest.update(data)
            part = destination / f"part-{len(parts):04d}.zst"
            part.write_bytes(compressor.compress(data))
            parts.append({"path": part.name, "sha256": sha256(part), "bytes": len(data)})
    write_json(destination / "MANIFEST.json", {
        "filename": source.name, "bytes": sum(part["bytes"] for part in parts),
        "sha256": digest.hexdigest(), "parts": parts,
    })


def restore(source, destination):
    manifest = json.loads((source / "MANIFEST.json").read_text())
    if destination.exists():
        raise FileExistsError(destination)
    output = NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False)
    temporary = Path(output.name)
    digest = hashlib.sha256()
    decoder = zstandard.ZstdDecompressor()
    written = 0
    try:
        with output:
            for index, entry in enumerate(manifest["parts"]):
                name = f"part-{index:04d}.zst"
                if entry["path"] != name or not 0 < entry["bytes"] <= PART_BYTES:
                    raise ValueError(f"Unexpected checkpoint part: {entry['path']}")
                part = source / name
                if sha256(part) != entry["sha256"]:
                    raise ValueError(f"Changed checkpoint part: {name}")
                encoded = part.read_bytes()
                if zstandard.frame_content_size(encoded) != entry["bytes"]:
                    raise ValueError(f"Unexpected compressed frame size: {name}")
                data = decoder.decompress(encoded, max_output_size=PART_BYTES)
                if len(data) != entry["bytes"]:
                    raise ValueError(f"Unexpected decompressed size: {name}")
                digest.update(data)
                written += output.write(data)
            if written != manifest["bytes"] or digest.hexdigest() != manifest["sha256"]:
                raise ValueError("Restored checkpoint does not match its SHA-256")
        destination.hardlink_to(temporary)
    finally:
        temporary.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pack", "restore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.operation == "pack":
        pack(args.source, args.destination)
    else:
        restore(args.source, args.destination)
