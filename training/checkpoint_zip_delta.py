"""Preserve an exact named PyTorch checkpoint without storing its tensors twice."""

import argparse
import base64
import json
import mmap
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile

import zstandard

from training.archive import sha256


LOCAL_HEADER = Struct("<4s5H3I2H")


def tensor_spans(path):
    with ZipFile(path) as archive, path.open("rb") as raw:
        for entry in archive.infolist():
            _, separator, name = entry.filename.partition("/")
            if not separator or not name.startswith("data/") or entry.compress_type != ZIP_STORED:
                continue
            raw.seek(entry.header_offset)
            signature, *_, filename_length, extra_length = LOCAL_HEADER.unpack(raw.read(LOCAL_HEADER.size))
            if signature != b"PK\x03\x04":
                raise ValueError(f"Invalid checkpoint tensor header for {name}")
            start = entry.header_offset + LOCAL_HEADER.size + filename_length + extra_length
            yield name, start, entry.file_size, entry.CRC


def pack(base, target, output):
    known = {name: (offset, size, crc) for name, offset, size, crc in tensor_spans(base)}
    spans = []
    with base.open("rb") as before, target.open("rb") as after, \
            mmap.mmap(before.fileno(), 0, access=mmap.ACCESS_READ) as previous, \
            mmap.mmap(after.fileno(), 0, access=mmap.ACCESS_READ) as current, \
            memoryview(previous) as previous_view, memoryview(current) as current_view:
        copied = 0
        for name, offset, size, crc in sorted(tensor_spans(target), key=lambda tensor: tensor[1]):
            if name not in known:
                continue
            old_offset, old_size, old_crc = known[name]
            if old_size != size or old_crc != crc:
                continue
            if previous_view[old_offset:old_offset + size] != current_view[offset:offset + size]:
                continue
            if copied < offset:
                spans.append(base64.b64encode(current[copied:offset]).decode("ascii"))
            spans.append([old_offset, size])
            copied = offset + size
        if copied < len(current):
            spans.append(base64.b64encode(current[copied:]).decode("ascii"))
        record = {"format": 1, "base_sha256": sha256(base), "target_sha256": sha256(target),
                  "target_bytes": len(current), "spans": spans}
    compressed = zstandard.ZstdCompressor(level=6).compress(json.dumps(record, separators=(",", ":")).encode())
    with output.open("xb") as stream:
        stream.write(compressed)


def restore(base, delta, output):
    data = json.loads(zstandard.ZstdDecompressor().decompress(delta.read_bytes()))
    if data["format"] != 1 or sha256(base) != data["base_sha256"]:
        raise ValueError("Checkpoint delta needs its exact base weights")
    staged = NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False)
    temporary = Path(staged.name)
    try:
        with staged, base.open("rb") as source:
            for span in data["spans"]:
                if isinstance(span, str):
                    staged.write(base64.b64decode(span, validate=True))
                    continue
                offset, remaining = span
                if offset < 0 or remaining < 0 or offset + remaining > base.stat().st_size:
                    raise ValueError("Invalid source span in checkpoint delta")
                source.seek(offset)
                while remaining:
                    chunk = source.read(min(remaining, 4 * 2**20))
                    if not chunk:
                        raise ValueError("Checkpoint base tensor is truncated")
                    staged.write(chunk)
                    remaining -= len(chunk)
        if temporary.stat().st_size != data["target_bytes"] or sha256(temporary) != data["target_sha256"]:
            raise ValueError("Restored checkpoint does not match the original SHA-256")
        output.hardlink_to(temporary)
    finally:
        temporary.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pack", "restore"))
    parser.add_argument("base", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (pack if args.operation == "pack" else restore)(args.base, args.source, args.output)
