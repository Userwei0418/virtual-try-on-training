"""Seal V6 training and evaluation artifacts for one final archive readback."""

import argparse
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

import zstandard

from training.archive import read_lines, sha256, write_json
from training.archive_v50 import verify
from training.archive_v53 import ALLOWED, forbidden
from training.garments_v60 import CATALOG, summarize
from training.teacher_v60 import LEDGER, UNSEEN


def seal(root, output, files):
    output.parent.mkdir(parents=True, exist_ok=True)
    entries = {}
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as file:
        temp = Path(file.name)
        try:
            with zstandard.ZstdCompressor(level=3).stream_writer(file, closefd=False) as compression:
                with tarfile.open(fileobj=compression, mode="w|") as archive:
                    for relative, expected in files:
                        path = root / relative
                        if relative.is_absolute() or ".." in relative.parts or path.is_symlink() or forbidden(relative):
                            raise ValueError(f"Unexpected archive member {relative}")
                        actual = sha256(path)
                        if expected is not None and actual != expected:
                            raise ValueError(f"Archive SHA-256 mismatch for {relative}")
                        entries[relative.as_posix()] = actual
                        archive.add(path, arcname=relative.as_posix(), recursive=False)
            file.close()
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)
    return {"bytes": output.stat().st_size, "sha256": sha256(output), "members": entries}


def batches(items, size):
    return (items[i:i + size] for i in range(0, len(items), size))


def pack(archive, garment_root, people):
    final = archive / "checkpoints/fashn_v15_fast_lora_v60.safetensors"
    if not final.is_file():
        raise ValueError("The final V6.0 distillation checkpoint has not been produced")
    if not summarize(garment_root)["phase2_ready"]:
        raise ValueError("Garment catalog failed its completeness check")
    sealed = {}

    def bundle(root, prefix, files):
        for index, group in enumerate(batches(files, 256)):
            path = Path("datasets/shards") / f"{prefix}-{index:04d}.tar.zst"
            sealed[path.as_posix()] = seal(root, archive / path, group)

    garments = [(Path(CATALOG), None), (Path("summary.json"), None)]
    if (garment_root / "quality-exclusions.json").is_file():
        garments.append((Path("quality-exclusions.json"), None))
    for record in read_lines(garment_root / CATALOG):
        garments.extend(((Path(record["path"]), record["sha256"]), (Path(record["alpha_mask"]), record["alpha_sha256"])))
    bundle(garment_root, "garments", garments)
    inputs = [(Path("datasets/v531_source_manifest.jsonl"), None), (Path("datasets/v531_source_summary.json"), None)]
    for record in read_lines(people / "datasets/v531_source_manifest.jsonl"):
        pair = Path(record["pair"])
        if pair.parent.as_posix() != "datasets/v531_inputs":
            raise ValueError("V6.0 source manifest contains an unapproved pair")
        inputs.extend(((pair / "person.png", record["input_sha256"]), (pair / "pose33.npy", None)))
    bundle(people, "person-inputs", inputs)
    for ledger in (LEDGER, UNSEEN):
        files = []
        for row in read_lines(archive / ledger):
            pair = Path(row["pair"])
            if pair.parent.as_posix() not in ("datasets/v60_teacher_pairs", "rejected_qc/v60",
                                               "datasets/v60_eval_teacher_pairs", "rejected_qc/v60_eval"):
                raise ValueError("V6.0 Teacher manifest contains an unapproved pair")
            if not set(row["files"]).issubset(ALLOWED):
                raise ValueError("V6.0 Teacher manifest contains an unapproved file")
            files.extend((pair / name, checksum) for name, checksum in row["files"].items())
        bundle(archive, ledger.stem, files)
    bulky = archive / "evaluations/holdout"
    if bulky.is_dir():
        bundle(archive, "holdout-sample-renders",
               [(p.relative_to(archive), None) for p in sorted(bulky.glob("*.png"))])
    skip_folders = (Path("datasets/v60_teacher_pairs"), Path("datasets/v60_eval_teacher_pairs"),
                    Path("rejected_qc"), Path("datasets/shards"))
    for file in sorted(archive.rglob("*")):
        relative = file.relative_to(archive)
        if (not file.is_file() or relative.name in ("MANIFEST.json", ".DS_Store") or file.suffix == ".tmp"
                or any(relative.is_relative_to(p) for p in skip_folders)
                or relative.is_relative_to("evaluations/holdout") and file.suffix == ".png"):
            continue
        if (file.is_symlink() or forbidden(relative)
                or relative.parts[0] not in ("datasets", "evaluations", "notebooks", "training_logs", "checkpoints")):
            raise ValueError(f"Unapproved V6 archive item {relative}")
        sealed[relative.as_posix()] = {"bytes": file.stat().st_size, "sha256": sha256(file)}
    write_json(archive / "MANIFEST.json", {"release": "v60", "files": sealed})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v60"))
    p.add_argument("--garments", type=Path, default=Path("data/garments_v60"))
    p.add_argument("--people", type=Path, default=Path("artifacts_archive/v53"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        verify(args.archive)
    else:
        pack(args.archive, args.garments, args.people)
