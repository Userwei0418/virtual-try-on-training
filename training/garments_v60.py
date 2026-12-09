"""Normalize approved flat-lay assets and maintain provenance and split isolation."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from training.archive import append_record, read_lines, sha256, write_json
from training.fashn_v15 import garment_identity


CATEGORIES = ("tshirt", "long_sleeve_tee", "shirt_blouse", "polo", "hoodie_sweatshirt",
              "knitwear", "jacket_coat", "tank_top", "dress_upper")
LIBRARY = Path("data/garments_v60")
CATALOG = "manifest.jsonl"
PHASH_RADIUS = 8


def active_catalog(root):
    rows = read_lines(root / CATALOG)
    exclusions = root / "quality-exclusions.json"
    if not exclusions.is_file():
        return rows
    disabled = {row["garment_id"] for row in json.loads(exclusions.read_text())["excluded"]}
    return [row for row in rows if row["garment_id"] not in disabled]


def connected_alpha(alpha):
    count, regions, stats, _ = cv2.connectedComponentsWithStats((alpha >= 128).astype(np.uint8), connectivity=8)
    if count < 2:
        raise ValueError("No opaque garment foreground")
    body = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest = stats[body, cv2.CC_STAT_AREA]
    if largest < .04 * alpha.size or largest > .96 * alpha.size:
        raise ValueError("Garment must be centered and separated from the background")
    if (alpha >= 128).sum() - largest > .035 * largest:
        raise ValueError("Multiple foreground objects in the photo")
    nearby = cv2.dilate((regions == body).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return np.where(nearby, alpha, 0).astype(np.uint8)


def background_alpha(rgb):
    """Matte a uniform studio background while keeping matching colors inside the garment."""
    boundary = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    background = np.median(boundary, axis=0)
    border_distance = np.linalg.norm(boundary.astype(np.float32) - background, axis=-1)
    tolerance = max(13., float(np.quantile(border_distance, .9)) + 8.)
    if tolerance > 30.:
        raise ValueError("The photo needs isolated garment alpha or a uniform studio background")
    distance = np.linalg.norm(rgb.astype(np.float32) - background, axis=-1)
    _, groups = cv2.connectedComponents((distance <= tolerance).astype(np.uint8), connectivity=4)
    visible = np.unique(np.concatenate((groups[0], groups[-1], groups[:, 0], groups[:, -1])))
    removable = np.isin(groups, visible[visible != 0])
    solid = (~removable).astype(np.uint8)
    near = cv2.dilate(solid, np.ones((3, 3), np.uint8)) != 0
    fringe = np.clip((distance - .5 * tolerance) / (.5 * tolerance), 0, 1) * 255
    return np.where(solid, 255, np.where(near, fringe, 0)).astype(np.uint8)


class GarmentMatting:
    """Local BiRefNet Lite inference for ordinary product photos."""

    def __init__(self, weights, *, threads=2):
        from threading import Lock

        self.weights = Path(weights)
        self.threads = threads
        self.lock = Lock()
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)

    def __call__(self, rgb):
        # Only complex uploads enter this path. Release the ONNX session at
        # the end of the call, and avoid loading two copies on concurrent uploads.
        with self.lock:
            return self.matte(rgb)

    def matte(self, rgb):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(str(self.weights), sess_options=options, providers=["CPUExecutionProvider"])
        resized = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
        resized -= np.array((.485, .456, .406), dtype=np.float32)
        resized /= np.array((.229, .224, .225), dtype=np.float32)
        value = np.ascontiguousarray(resized.transpose(2, 0, 1)[None])
        logits = session.run(None, {session.get_inputs()[0].name: value})[0][0, 0]
        alpha = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
        return np.rint(cv2.resize(alpha, rgb.shape[:2][::-1], interpolation=cv2.INTER_LINEAR) * 255).astype(np.uint8)


def studio_alpha(rgb):
    """Use border flood-fill only when the studio background and edge contrast agree."""
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])).astype(np.float32)
    color = np.median(border, axis=0)
    if np.quantile(np.abs(border-color).max(axis=1), .995) > 7:
        return None
    try:
        alpha = connected_alpha(background_alpha(rgb))
    except ValueError:
        return None
    solid = (alpha >= 128).astype(np.uint8)
    if any(edge.any() for edge in (solid[0], solid[-1], solid[:, 0], solid[:, -1])):
        return None
    inside = cv2.erode(solid, np.ones((3, 3), np.uint8)) != 0
    core = cv2.erode(solid, np.ones((7, 7), np.uint8)) != 0
    edge = inside & ~core
    if not edge.any() or np.quantile(np.linalg.norm(rgb[edge].astype(np.float32)-color, axis=1), .10) < 30:
        return None
    return alpha


def extend_studio_edge(rgb, alpha):
    inner = cv2.erode((alpha >= 250).astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    if not inner.any():
        return
    edge = (alpha > 0) & ~inner
    _, labels = cv2.distanceTransformWithLabels((~inner).astype(np.uint8), cv2.DIST_L2, 5,
                                               labelType=cv2.DIST_LABEL_PIXEL)
    foreground = np.zeros((int(labels.max())+1, 3), dtype=np.uint8)
    foreground[labels[inner]] = rgb[inner]
    rgb[edge] = foreground[labels[edge]]


def normalize(image, matting=None, *, prefer_studio=False):
    image = ImageOps.exif_transpose(image)
    if min(image.size) < 96 or max(image.size) > 8192 or image.width * image.height > 24_000_000:
        raise ValueError("Garment dimensions are outside the supported range")
    image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    rgba = np.array(image.convert("RGBA"))
    alpha = rgba[..., 3]
    studio = False
    if alpha.min() == 255:
        fast_alpha = studio_alpha(rgba[..., :3]) if prefer_studio else None
        studio = fast_alpha is not None
        alpha = fast_alpha if studio else (matting(rgba[..., :3]) if matting is not None else background_alpha(rgba[..., :3]))
    alpha = connected_alpha(alpha)
    if studio:
        extend_studio_edge(rgba[..., :3], alpha)
    rgba[..., 3] = alpha
    rgba[alpha == 0] = 0
    garment = Image.fromarray(rgba)
    bounds = garment.getbbox()
    pad = round(max(bounds[2] - bounds[0], bounds[3] - bounds[1]) * .07)
    crop = garment.crop(bounds)
    return ImageOps.expand(crop, border=pad, fill=(0, 0, 0, 0))


def fingerprint(image):
    rgb = Image.new("RGB", image.size, "white")
    rgb.paste(image, mask=image.getchannel("A"))
    canvas = ImageOps.pad(rgb, (32, 32), Image.Resampling.LANCZOS, color="white")
    frequencies = cv2.dct(np.asarray(canvas.convert("L"), np.float32))[:8, :8].ravel()[1:]
    threshold = np.median(frequencies)
    bits = "".join("1" if v > threshold else "0" for v in frequencies)
    return f"{int(bits, 2):016x}"


def import_garment(root, path, *, category, split, source, license_name, source_asset_sha256=None, license_url=None):
    if category not in CATEGORIES or split not in ("train", "heldout") or not source or not license_name:
        raise ValueError("Missing garment category, split, source, or license")
    raw_hash = sha256(path)
    with Image.open(path) as photo:
        if photo.format not in ("JPEG", "PNG"):
            raise ValueError("Garment image must be a PNG or JPEG")
        image = normalize(photo)
    identifier = garment_identity(image)
    phash = fingerprint(image)
    catalog = root / CATALOG
    for row in read_lines(catalog):
        if identifier == row["garment_id"]:
            if row["split"] != split:
                raise ValueError("Exact duplicate across garment splits")
            return row
        if row["split"] != split and (int(row["phash"], 16) ^ int(phash, 16)).bit_count() <= PHASH_RADIUS:
            raise ValueError("Near duplicate across garment splits")
    dest = root / split / f"{identifier}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest)
    mask = dest.with_suffix(".alpha.png")
    image.getchannel("A").save(mask)
    row = {"garment_id": identifier, "category": category, "split": split, "path": dest.relative_to(root).as_posix(),
           "alpha_mask": mask.relative_to(root).as_posix(), "sha256": sha256(dest), "alpha_sha256": sha256(mask),
           "source_sha256": source_asset_sha256 or raw_hash, "phash": phash, "source": source,
           "license": license_name, "license_url": license_url}
    append_record(catalog, row)
    return row


def summarize(root):
    rows = read_lines(root / CATALOG)
    counts = Counter(row["split"] for row in rows)
    categories = Counter(row["category"] for row in rows)
    for row in rows:
        for path_key, digest_key in (("path", "sha256"), ("alpha_mask", "alpha_sha256")):
            if sha256(root / row[path_key]) != row[digest_key]:
                raise ValueError(f"Garment archive integrity failed for {row['garment_id']}")
    totals = dict(counts)
    ready = totals.get("train", 0) >= 300 and totals.get("heldout", 0) >= 40 and all(
        categories[name] >= 15 for name in CATEGORIES)
    result = {"splits": totals, "categories": dict(categories), "phase2_ready": ready}
    write_json(root / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=LIBRARY)
    p.add_argument("--records", type=Path, help="Approved per-image records with path, category, split, source and license.")
    args = p.parse_args()
    if args.records:
        for row in read_lines(args.records):
            import_garment(args.root, Path(row["path"]), category=row["category"], split=row["split"],
                           source=row["source"], license_name=row["license"], license_url=row.get("license_url"))
    print(json.dumps(summarize(args.root), indent=2))
