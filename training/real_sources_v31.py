"""Curate licensed Open Images portraits with pose, clothing and blind-set deduplication."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
from itertools import islice
from pathlib import Path
import re
import threading
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from training.archive import read_lines, sha256, write_json
from training.teacher_factory import PoseReader
from training.teacher_v30 import restore_pose

MODEL = Path("dist/assets/selfie_multiclass_256x256.tflite")
BUCKET = "https://open-images-dataset.s3.amazonaws.com"
LICENSES = {"creativecommons.org/licenses/by/2.0": "CC-BY-2.0",
            "creativecommons.org/licenses/by/4.0": "CC-BY-4.0",
            "creativecommons.org/publicdomain/zero/1.0": "CC0-1.0"}
SOURCES = "https://storage.googleapis.com/openimages/web/download_v7.html"


class SemanticParser:
    def __init__(self):
        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, output_category_mask=False,
            output_confidence_masks=True)
        self.segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)
        self._lock = threading.Lock()

    def __call__(self, rgb):
        size = (256, max(1, round(256 * rgb.shape[0] / rgb.shape[1])))
        reduced = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(reduced))
        with self._lock:
            result = self.segmenter.segment(image)
            maps = result.confidence_masks
            if len(maps) != 6:
                raise ValueError(f"Expected six human parse maps, got {len(maps)}")
            return np.stack([mask.numpy_view().reshape(mask.height, mask.width).copy()
                             for mask in maps]).astype(np.float32)


def phash(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    coeff = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8]
    bits = coeff.ravel()[1:] >= np.median(coeff.ravel()[1:])
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def cc_license(url):
    source = urlparse(url)
    return LICENSES.get((source.netloc + source.path).rstrip("/"))


def candidates(boxes, metadata, subset, dominant_only=False):
    with boxes.open(newline="") as handle:
        source = list(csv.DictReader(handle))
    counts = Counter(row["ImageID"] for row in source)
    subject_areas = Counter()
    if dominant_only:
        for person in source:
            x0, x1, y0, y1 = (float(person[key]) for key in ("XMin", "XMax", "YMin", "YMax"))
            subject_areas[person["ImageID"]] += (x1 - x0) * (y1 - y0)
    allowed = {}
    for person in source:
        sample = person["ImageID"]
        if (counts[sample] > 1) != dominant_only or not re.fullmatch(r"[a-f0-9]{16}", sample):
            continue
        if person.get("AgePresentation") == "Young" or any(person.get(key) == "1" for key in ("IsGroupOf", "IsDepictionOf")):
            continue
        x0, x1, y0, y1 = (float(person[key]) for key in ("XMin", "XMax", "YMin", "YMax"))
        if dominant_only and (x1 - x0) * (y1 - y0) < .80 * subject_areas[sample]:
            continue
        if x1 - x0 >= .25 and y1 - y0 >= .34:
            allowed[sample] = (x0, y0, x1, y1)
    kept = []
    with metadata.open(newline="") as handle:
        for row in csv.DictReader(handle):
            image_id = row["ImageID"]
            license = cc_license(row["License"])
            if image_id in allowed and license and row["Author"] and row["OriginalLandingURL"]:
                url = f"{BUCKET}/{subset}/{image_id}.jpg"
                kept.append(dict(sample_id=f"oi-{image_id}", identity=f"oi-{image_id}",
                                 job_id=f"open-images-flickr-{row['AuthorProfileURL'] or row['Author']}",
                                 image_id=image_id, source_url=url, license=license, license_url=row["License"],
                                 attribution=row["Author"], author_url=row["AuthorProfileURL"], title=row["Title"],
                                 original_url=row["OriginalLandingURL"], dataset=SOURCES,
                                 source_kind="licensed_photo", annotation_box=allowed[image_id]))
    if not kept:
        raise ValueError("No recognized, attributed licenses among the candidate images")
    random_key = lambda row: hashlib.blake2s(row["image_id"].encode(), digest_size=8).digest()
    return sorted(kept, key=random_key)


def crop_to_person(image, box):
    w, h = image.size
    x0, y0, x1, y1 = box
    subject_width, subject_height = (x1 - x0) * w, (y1 - y0) * h
    center = (x0 + x1) * w / 2
    crop_w = min(w, int(max(subject_width * 1.45, subject_height * .68)))
    crop_h = min(h, max(round(crop_w * 1.5), int(subject_height * .77)))
    left = int(np.clip(center - crop_w / 2, 0, w - crop_w))
    top = int(np.clip(y0 * h - .12 * crop_h, 0, h - crop_h))
    right, bottom = left + crop_w, top + crop_h
    return image.crop((left, top, right, bottom)), (left, top, right, bottom)


def fit_576_canvas(image):
    w, h = image.size
    target_w, target_h = 576, 864
    scale = min(target_w / w, target_h / h)
    iw, ih = round(w * scale), round(h * scale)
    resized = np.array(image.resize((iw, ih), Image.Resampling.LANCZOS))
    left, top = (target_w - iw) // 2, (target_h - ih) // 2
    return cv2.copyMakeBorder(resized, top, target_h - ih - top, left, target_w - iw - left, cv2.BORDER_REPLICATE)


def curation(archive, boxes, metadata, subset, target, workers, limit=None, blind_dir=None,
             exclude_registries=(), dominant_only=False):
    root = archive / "datasets" / f"open_images_{subset}"
    root.mkdir(exist_ok=True, parents=True)
    registry = root.parent / f"open_images_{subset}.jsonl"
    checked = root.parent / f"open_images_{subset}_screening.jsonl"
    prior = read_lines(registry)
    done = {row["sample_id"] for row in read_lines(checked)} | {row["sample_id"] for row in prior}
    excluded = [row for registry in exclude_registries for row in read_lines(registry)]
    train_registry = read_lines(root.parent / "open_images_train.jsonl") if subset == "validation" else []
    blocked_ids = {row["sample_id"] for row in excluded}
    authors_used = {row["job_id"] for row in train_registry}
    prior_val_authors = {row["job_id"] for row in excluded if row["split"] == "val"}
    source = [item for item in candidates(boxes, metadata, subset, dominant_only)
              if item["sample_id"] not in done | blocked_ids
              and item["job_id"] not in authors_used | prior_val_authors]
    if limit:
        source = source[:limit]
    history = blind_dir or archive.parent / "datasets/blind_test_6"
    blind = []
    for file in history.glob("*.png"):
        with Image.open(file) as original:
            blind.append(phash(np.asarray(original.convert("RGB"))))
    selected = [int(row["perceptual_hash"], 16) for row in (*prior, *train_registry, *excluded)]
    parser_hash = sha256(MODEL)
    local = threading.local()
    cv2.setNumThreads(1)

    def screening(row):
        try:
            with urlopen(Request(row["source_url"], headers={"User-Agent": "PFWarpTryOn-OpenImages/3.1"}), timeout=12) as stream:
                raw = stream.read(20 << 20)
            with Image.open(BytesIO(raw)) as image:
                original = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, URLError, HTTPError, UnidentifiedImageError, ValueError):
            return row, None, None, None, "source_unavailable"
        if min(original.size) < 280:
            return row, None, None, None, "small_source"
        if not hasattr(local, "pose"):
            local.pose = PoseReader()
            local.parser = SemanticParser()
        shot, crop = crop_to_person(original, row["annotation_box"])
        rgb = fit_576_canvas(shot)
        points = restore_pose(rgb, local.pose)
        if points is None or points[11:13, 3].min() < .43:
            return row, None, None, None, "shoulders_not_visible"
        span = float(abs(points[11, 0] - points[12, 0]))
        if not .18 <= span <= .85:
            return row, None, None, None, "shoulder_span"
        masks = local.parser(rgb)
        belongs = masks.argmax(axis=0)
        upper_clothes = float((belongs == 4).mean())
        if not .075 <= upper_clothes <= .67 or (belongs == 0).mean() < .04:
            return row, None, None, None, "insufficient_clothes_or_background"
        body = (belongs != 0).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(body)
        if count > 2:
            areas = sorted(stats[1:, cv2.CC_STAT_AREA], reverse=True)
            if areas[1] > max(.14 * areas[0], .035 * body.size):
                return row, None, None, None, "multiple_foregrounds"
        return {**row, "crop_xyxy": crop, "shoulder_span": span, "clothes_fraction": upper_clothes,
                "original_sha256": hashlib.sha256(raw).hexdigest()}, rgb, points, masks, None

    accepted = len(prior)
    counts = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool, checked.open("a", buffering=1) as log, registry.open("a", buffering=1) as index:
        import json
        remaining = iter(source)
        step = 0
        while accepted < target:
            small = list(islice(remaining, workers * 3))
            if not small:
                break
            for row, rgb, points, masks, error in pool.map(screening, small):
                step += 1
                if error is None:
                    signature = phash(rgb)
                    if any((signature ^ saved).bit_count() <= 6 for saved in blind + selected):
                        error = "near_duplicate"
                    else:
                        selected.append(signature)
                log.write(json.dumps({"sample_id": row["sample_id"], "reason": error}) + "\n")
                counts[error or "selected"] += 1
                if error is None:
                    directory = root / row["sample_id"]
                    directory.mkdir(exist_ok=True)
                    person = directory / "person.jpg"
                    Image.fromarray(rgb).save(person, quality=93, subsampling=0)
                    np.save(directory / "pose33.npy", points)
                    np.savez_compressed(directory / "parse6.npz", probability=np.uint8(np.rint(masks * 255)))
                    split = "val" if subset == "validation" else "train"
                    index.write(json.dumps({**row, "perceptual_hash": f"{signature:016x}", "input_sha256": sha256(person),
                                            "pair": str(directory.relative_to(archive)), "split": split,
                                            "person_name": person.name, "public_source_subset": subset,
                                            "transform": "subject crop, Lanczos, edge padding",
                                            "parser_sha256": parser_hash}) + "\n")
                    accepted += 1
                if step % (workers * 3) == 0 or accepted == target:
                    print(f"Open Images {subset} step {step}/{len(source)} · curated={accepted}/{target} {dict(counts)}",
                          flush=True)
                if accepted >= target:
                    break
    write_json(root.parent / f"open_images_{subset}_summary.json",
               {"curated": accepted, "screened_this_run": sum(counts.values()), "screening": dict(counts), "source": SOURCES})
    return accepted


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--boxes", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--subset", choices=("train", "validation", "test"), required=True)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int)
    p.add_argument("--blind-dir", type=Path)
    p.add_argument("--exclude-registries", type=Path, nargs="*", default=())
    p.add_argument("--dominant-only", action="store_true",
                   help="Screen multi-person photos where one person occupies at least 80%% of annotated person area")
    curation(**vars(p.parse_args()))
