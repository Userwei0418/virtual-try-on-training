"""Seal the local curated images and semantic metadata in independently checked LFS shards."""
import argparse
import json
from pathlib import Path

from training.archive import read_lines, sha256, write_json
from training.archive_v30 import pack


def seal(archive, subset, batch, *, partial):
    datasets = archive / "datasets"
    source = datasets / f"open_images_{subset}.jsonl"
    rows = read_lines(source)
    report = datasets / f"open_images_{subset}_asset_packs.json"
    previous = json.loads(report.read_text()) if report.is_file() else {"count": 0, "packs": []}
    stop = len(rows) // batch * batch if partial else len(rows)
    included = int(previous["count"])
    if included > stop:
        raise ValueError("Refusing to discard previously sealed curated frames")
    for start in range(included, stop, batch):
        group = rows[start:min(start + batch, stop)]
        hashes = {}
        for row in group:
            rel = Path(row["pair"])
            person = archive / rel / row["person_name"]
            candidate_sha = sha256(person)
            if candidate_sha != row["input_sha256"]:
                raise ValueError(f"Input source changed: {row['sample_id']}")
            hashes[row["sample_id"]] = {
                "person": candidate_sha, "pose33": sha256(archive / rel / "pose33.npy"),
                "semantic6": sha256(archive / rel / "parse6.npz"),
            }
        archive_file = pack(archive, f"v31_curated_{subset}_{start:05d}",
                            [str(Path(r["pair"]).relative_to("datasets")) for r in group])
        previous["packs"].append({"path": archive_file.name, "sha256": sha256(archive_file),
                                  "bytes": archive_file.stat().st_size, "samples": hashes})
        previous["count"] = start + len(group)
        write_json(report, previous)
        print(f"Sealed {subset} {previous['count']}/{stop}: {archive_file.name}", flush=True)
    return previous["count"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v30"))
    p.add_argument("--subset", choices=("train", "validation"), required=True)
    p.add_argument("--batch", type=int, default=200)
    p.add_argument("--partial", action="store_true")
    seal(**vars(p.parse_args()))
