"""Store an exact checkpoint in independently verifiable Git LFS parts."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import zstandard

from training.archive import sha256, write_json

PART_BYTES = 22 * 2**20


def shuffle_words(data, *, reverse=False):
    """Group matching byte positions in 32-bit values for lossless compression."""
    aligned = len(data) - len(data) % 4
    words = np.frombuffer(data, dtype=np.uint8, count=aligned)
    lanes = words.reshape(4, -1) if reverse else words.reshape(-1, 4)
    return lanes.T.tobytes() + data[aligned:]


def pack(source, destination):
    digest = hashlib.sha256()
    compressor = zstandard.ZstdCompressor(level=3)
    shuffle_compressor = zstandard.ZstdCompressor(level=7)
    parts = []
    with source.open("rb") as stream:
        destination.mkdir(parents=True)
        while data := stream.read(PART_BYTES):
            digest.update(data)
            part = destination / f"part-{len(parts):04d}.zst"
            encoded = compressor.compress(data)
            shuffled = shuffle_compressor.compress(shuffle_words(data))
            encoding = "raw"
            if len(shuffled) < len(encoded):
                encoded, encoding = shuffled, "word_shuffle"
            part.write_bytes(encoded)
            parts.append({"path": part.name, "sha256": sha256(part), "bytes": len(data), "encoding": encoding})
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
                encoding = entry.get("encoding", "raw")
                if encoding == "word_shuffle":
                    data = shuffle_words(data, reverse=True)
                elif encoding != "raw":
                    raise ValueError(f"Unexpected checkpoint encoding: {encoding}")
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
