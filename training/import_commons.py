"""Import manually reviewed CC0 photographs from a Wikimedia Commons catalog."""
import argparse
from hashlib import sha1
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps

from training.archive import append_record, sha256
from training.coordinates import crop_box
from training.source_pool import SIZE, pack_directory
from training.teacher_factory import PoseReader

AGENT = "PF-WarpTryOn/1.1 CC0 photo provenance (https://github.com/Userwei0418/virtual-try-on-training)"


def import_photos(catalog, approved, output, raw, provenance):
    output.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    provenance.mkdir(parents=True, exist_ok=True)
    approved = set(approved)
    rows = json.loads(catalog.read_text())
    entries = {row["pageid"]: row for row in rows}
    reader = PoseReader()
    index = output / "source_pool.jsonl"
    temporary = index.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    accepted = []
    for page in sorted(approved):
        row = entries[page]
        url = urlsplit(row["url"])
        if row["license"] != "CC0-1.0" or url.hostname != "upload.wikimedia.org":
            raise ValueError(f"Unverified Commons image: {row['title']}")
        name = f"commons_{page}"
        original = raw / f"{name}{Path(url.path).suffix.lower()}"
        if not original.is_file():
            request = Request(row["url"], headers={"User-Agent": AGENT})
            with urlopen(request, timeout=60) as response:
                original.write_bytes(response.read())
        with original.open("rb") as stream:
            received = sha1(stream.read()).hexdigest()
        if received != row["commons_sha1"]:
            raise ValueError(f"Commons file differs from catalog: {row['title']}")
        with Image.open(original) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        pose = reader(np.array(image))
        box = None if pose is None else crop_box(pose, *image.size)
        if not box or min(box[2:]) < 280 or min(pose[[0, 11, 12], 3]) < .5:
            print(f"QC rejected {row['title']}: upper-body pose or source resolution", flush=True)
            continue
        x, y, w, h = box
        frame = f"{name}.jpg"
        image.crop((x, y, x+w, y+h)).resize(SIZE, Image.Resampling.LANCZOS).save(output / frame, quality=96)
        append_record(temporary, {"sample_id": name, "file": frame, "identity": name, "split": "train",
                      "source_kind": "licensed_photo", "source": row["source"], "source_url": row["url"],
                      "license": row["license"], "license_url": row["license_url"],
                      "original_sha256": sha256(original), "original_crop_xywh": box})
        accepted.append({**row, "original_sha256": sha256(original), "original_file": original.name})
    if not accepted:
        raise RuntimeError("No reviewed Commons photograph passed source QC")
    temporary.replace(index)
    (raw / "license_and_sources.json").write_text(json.dumps(accepted, ensure_ascii=False, indent=2) + "\n")
    pack_directory(raw, provenance / "commons-cc0-originals.zip")
    print(f"Passed {len(accepted)} manually reviewed CC0 photographs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--approved", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args()
    import_photos(args.catalog, args.approved, args.output, args.raw, args.provenance)
