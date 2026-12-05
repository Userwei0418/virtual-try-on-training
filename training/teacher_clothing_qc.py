"""Check retained source clothing and visible prints without supervision."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from training.archive import append_record, read_lines
from training.teacher_v30 import pose_regions

FIELD = "retained_original_clothes_ratio"
REASON = "retained_original_clothing"
THRESHOLD = .08
REVIEW = Path("datasets/v40_teacher_clothing_review.jsonl")
VISUAL_REVIEW = Path("v40/evaluations/label_review/visual_exclusions.jsonl")
UNLABELLED_PRINT_FLOOR = .007


def unlabelled_print_ratio(person, teacher, points, teacher_parse):
    """Measure a changed orange island on dark torso fabric, normalized by shoulder area."""
    height, width = teacher.shape[:2]
    _, torso, _, _, head, _, _, _, span = pose_regions(points, height, width)
    hue, saturation, value = cv2.cvtColor(teacher, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    changes = cv2.absdiff(person, teacher).mean(axis=2) / 255
    clothes = teacher_parse[..., 4]
    identity = teacher_parse[..., 1:4].sum(axis=2)
    highest, lowest = teacher.max(axis=2), teacher.min(axis=2)
    dark = (highest < 128) & (highest - lowest < 45) & (clothes >= .60)
    dark_border = cv2.dilate(dark.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    orange = (torso & ~head & (hue >= 3) & (hue <= 31) & (saturation >= 60) & (value >= 55)
              & (identity < .20) & (clothes >= .55) & (changes >= .04))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(orange.astype(np.uint8))
    area = stats[:, cv2.CC_STAT_AREA]
    near_dark = np.bincount(labels[dark_border], minlength=count)
    island = (near_dark >= .16 * area) & (area < .5 * span**2)
    island[0] = False
    return float(area[island].max() / span**2) if island.any() else 0.


def retained_clothing(person, teacher, points, original_clothes, masks):
    """Measure a source-color island inside the clothed torso, excluding skin and the new print."""
    if points is None or points[11:13, 3].min() < .25:
        return None
    h, w = person.shape[:2]
    pose = points[:, :2] * np.array((w, h), dtype=np.float32)
    center = pose[11:13].mean(0)
    lateral = pose[12] - pose[11]
    span = np.linalg.norm(lateral)
    if span <= 2:
        return None
    lateral /= span
    vertical = np.array((-lateral[1], lateral[0]), dtype=np.float32)
    if vertical[1] < 0:
        vertical = -vertical
    yy, xx = np.ogrid[:h, :w]
    dx, dy = xx.astype(np.float32) - center[0], yy.astype(np.float32) - center[1]
    across = (dx * lateral[0] + dy * lateral[1]) / span
    down = (dx * vertical[0] + dy * vertical[1]) / span
    extent = 1.45
    if points[23:25, 3].min() >= .45:
        hip_center = pose[23:25].mean(0)
        extent = np.clip((hip_center - center) @ vertical / span - .12, .65, 1.40)
    core = (np.abs(across) < .50) & (down > .14) & (down < extent)
    old_clothes = cv2.resize(original_clothes, (w, h), interpolation=cv2.INTER_LINEAR)
    body = core & (old_clothes >= 130 / 255) & (masks["fg"] < 80 / 255)
    body_pixels = int(body.sum())
    if not body_pixels:
        return None
    old_chroma = person.max(axis=-1) - person.min(axis=-1)
    new_chroma = teacher.max(axis=-1) - teacher.min(axis=-1)
    logo = cv2.dilate((masks["logo"] > 128 / 255).astype(np.uint8), np.ones((7, 7), np.uint8))
    luminance = cv2.cvtColor(person, cv2.COLOR_RGB2GRAY)
    retained = (body & (masks["fabric"] > 128 / 255) & (logo == 0)
                & (old_chroma > 65) & (new_chroma > 50) & (luminance >= 52)
                & (cv2.absdiff(person, teacher).max(axis=-1) < 28))
    count, _, areas, _ = cv2.connectedComponentsWithStats(retained.astype(np.uint8))
    return float(areas[1:, cv2.CC_STAT_AREA].max() / body_pixels) if count > 1 else 0.


def excluded_pairs(archive):
    reviews = (archive / REVIEW, archive.parent / VISUAL_REVIEW)
    return {row["sample_id"] for path in reviews for row in read_lines(path) if row["rejected"]}


def review_archived_pairs(archive, rows):
    path = archive / REVIEW
    reviewed = {row["sample_id"] for row in read_lines(path)}
    added = 0
    for row in rows:
        sample = row["sample_id"]
        if not row["accepted"] or sample in reviewed or FIELD in row.get("qc_metrics", {}):
            continue
        folder = archive / row["pair"]
        with Image.open(folder / row["person_name"]) as asset:
            person = np.array(asset.convert("RGB"))
        with Image.open(folder / "teacher.png") as asset:
            teacher = np.array(asset.convert("RGB"))
        with np.load(folder / "parse6.npz", allow_pickle=False) as stored:
            original = stored["probability"][4].squeeze().astype(np.float32) / 255
        masks = {}
        for name in ("fg", "fabric", "logo"):
            with Image.open(folder / f"{name}.png") as asset:
                masks[name] = np.array(asset.convert("L"), dtype=np.float32) / 255
        points = np.load(folder / "pose33.npy", allow_pickle=False)
        score = retained_clothing(person, teacher, points, original, masks)
        rejected = score is not None and score >= THRESHOLD
        append_record(path, {"sample_id": sample, "split": row["split"], "rejected": rejected,
                             FIELD: score, "reason": REASON if rejected else None})
        added += 1
    return added
