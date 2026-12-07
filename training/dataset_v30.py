"""Aspect-mixed, clip-grouped supervision for the V3.0 student."""
from collections import defaultdict
import hashlib
import math
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from training.archive import SEED, read_lines
from training.source_pool import CG, PHOTO
from training.teacher_v30 import FLOW, photograph

PORTRAIT = (576, 384)
LANDSCAPE = (320, 576)
SHAPES = (PORTRAIT, LANDSCAPE)
MASKS = ("fabric", "hull", "fg", "erase", "logo")


def choose_window(points, source_shape, shape, style, rng):
    h, w = source_shape
    height, width = shape
    if shape == PORTRAIT:
        target_width = h * width / height
        if w <= target_width + 1:
            return (0., 0., float(w), float(h))
        center = float(points[11:13, 0].mean()) * w
        # Portrait resolution for native landscape masters: preserve shoulder scale
        # and extend the camera canvas vertically if their arms reach the sides.
        cw = min(w, max(target_width, abs(float(points[11, 0] - points[12, 0])) * w * 2.15))
        ch = cw * height / width
        return (center - cw / 2, (h - ch) * .38, cw, ch)
    span = float(np.linalg.norm((points[11, :2] - points[12, :2]) * [w, h]))
    center_x, center_y = points[11:13, :2].mean(0) * [w, h]
    known_nose = points[0, 3] >= .25 and 0 <= points[0, 1] <= 1
    nose_y = float(points[0, 1]) * h if known_nose else center_y - .48 * span
    has_hips = points[23:25, 3].min() >= .35 and np.max(points[23:25, 1]) <= 1
    hip_y = float(points[23:25, 1].mean()) * h if has_hips else center_y + span
    if style == 0:
        # Enforce the framing bounds whenever the observed joints permit them.
        fractions = [rng.uniform(.42, .86) for _ in range(12)] + [.86]
        for fraction in fractions:
            cw = span / fraction
            ch = cw * height / width
            low = max(nose_y - .08 * ch, center_y - .91 * ch)
            high = min(nose_y + .12 * ch, hip_y - 1.051 * ch, center_y - .13 * ch)
            if low <= high:
                top = rng.uniform(low, high)
                break
        else:
            cw = span / fractions[-1]
            ch = cw * height / width
            top = center_y - .73 * ch
    else:
        cw = span / rng.uniform(*((.28, .45) if style == 1 else (.20, .30)))
        ch = cw * height / width
        top = min(nose_y - .10 * ch, center_y - .32 * ch)
    left = center_x - cw * rng.uniform(.45, .55)
    return left, top, cw, ch


def chin_only_window(points, source_shape, rng):
    """Place the upper frame edge below the nose and retain both shoulders."""
    height, width = source_shape
    shoulders = points[11:13, :2] * (width, height)
    span = float(np.ptp(shoulders[:, 0]))
    nose = points[0]
    if span < 1 or points[11:13, 3].min() < .35 or nose[3] < .25 or not 0 <= nose[1] <= 1:
        return None

    nose_y = float(nose[1] * height)
    shoulder_top, shoulder_bottom = sorted(shoulders[:, 1])
    mouth = points[9:11]
    visible_mouth = (mouth[:, 3] >= .25) & (mouth[:, 1] > nose[1]) & (mouth[:, 1] <= 1)
    hips = points[23:25]
    visible_hips = (hips[:, 3] >= .35) & (hips[:, 1] >= 0) & (hips[:, 1] <= 1)

    # Each bound gives the allowed crop-top coordinate as a function of crop height.
    lower = ((nose_y, .012), (shoulder_bottom, -.94))
    upper = [(nose_y, .12), (shoulder_top, -.04)]
    if visible_mouth.any():
        mouth_y = float(mouth[visible_mouth, 1].mean() * height)
        upper.append((mouth_y, .018))
    bounds = [upper]
    if visible_hips.any():
        hip_y = float(hips[visible_hips, 1].min() * height)
        bounds.insert(0, [*upper, (hip_y, -1.025)])

    aspect = LANDSCAPE[0] / LANDSCAPE[1]
    for maxima in bounds:
        minimum, maximum = span * aspect / .854, span * aspect / .423
        for origin, rate in lower:
            for upper_origin, upper_rate in maxima:
                rate_difference = rate - upper_rate
                if rate_difference > 0:
                    maximum = min(maximum, (upper_origin - origin) / rate_difference)
                elif rate_difference < 0:
                    minimum = max(minimum, (upper_origin - origin) / rate_difference)
        if minimum <= maximum:
            crop_height = rng.uniform(minimum, maximum)
            crop_width = crop_height / aspect
            top = rng.uniform(max(origin + rate * crop_height for origin, rate in lower),
                              min(origin + rate * crop_height for origin, rate in maxima))
            center = shoulders[:, 0].mean() + rng.uniform(-.05, .05) * crop_width
            return center - crop_width / 2, top, crop_width, crop_height
    return None


def camera_frame(image, points, shape, style, rng, *, chin_only=False):
    h, w = image.shape[:2]
    height, width = shape
    crop = chin_only_window(points, (h, w), rng) if chin_only and style == 0 and shape == LANDSCAPE else None
    left, top, cw, ch = crop if crop is not None else choose_window(points, (h, w), shape, style, rng)
    sx, sy = cw / width, ch / height
    inv = np.array([[sx, 0, left + (sx - 1) / 2], [0, sy, top + (sy - 1) / 2]], np.float32)
    normalized = points.copy()
    normalized[:, 0] = (points[:, 0] * w - left) / cw
    normalized[:, 1] = (points[:, 1] * h - top) / ch
    normalized[:, 2] *= w / cw
    offscreen = ((normalized[:, :2] < 0) | (normalized[:, :2] > 1)).any(1)
    normalized[offscreen, 3] = .01
    return inv, normalized


def warp_image(image, inv, shape, is_mask=False):
    height, width = shape
    # Virtual webcam framing may extend beyond a portrait master. Edge-extend
    # the photographed scene and clear supervision beyond its measured pixels.
    return cv2.warpAffine(image, inv, (width, height), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT if is_mask else cv2.BORDER_REPLICATE)


class TeacherPairsV30(Dataset):
    def __init__(self, archive, split, shape, style=None):
        self.archive = archive
        self.shape = shape
        self.training = split == "train"
        self.style = style
        rows = read_lines(archive / "datasets/dataset_manifest.jsonl")
        by_group, by_hash = {}, {}
        for row in rows:
            group = row.get("job_id", row["identity"])
            if by_group.setdefault(group, row["split"]) != row["split"]:
                raise ValueError(f"Source group crosses splits: {group}")
            image_hash = row["input_sha256"]
            if by_hash.setdefault(image_hash, row["split"]) != row["split"]:
                raise ValueError(f"Source frame crosses splits: {image_hash}")
        current = [r for r in rows if r["split"] == split and r["accepted"]]
        photos = [r for r in current if r["source_kind"] in PHOTO | {FLOW}]
        cg = [r for r in current if r["source_kind"] == CG and r.get("camera_projection") == "PERSP"]
        self.rows = photos + sorted(cg, key=lambda r: r["sample_id"])[:len(photos) * 15 // 85]
        if not self.rows:
            raise ValueError(f"No V3.0 pairs in {split}")
        groups = defaultdict(list)
        for i, row in enumerate(self.rows):
            if row.get("job_id") and "frame_index" in row and "_vid_" in row["job_id"]:
                groups[row["job_id"]].append((row["frame_index"], i))
        self.neighbors = {}
        for frames in groups.values():
            frames.sort()
            for (left, a), (right, b) in zip(frames, frames[1:]):
                if right - left == 1:
                    self.neighbors[a] = b
                    self.neighbors.setdefault(b, a)

    def __len__(self):
        return len(self.rows)

    def frame_transform(self, source, points, style, seed):
        return camera_frame(source, points, self.shape, style, random.Random(seed))

    def frame(self, index, style, seed):
        row = self.rows[index]
        folder = self.archive / row["pair"]
        points = np.load(folder / "pose33.npy", allow_pickle=False)
        source = photograph(folder / row["person_name"])
        target = photograph(folder / "teacher.png")
        inv, points = self.frame_transform(source, points, style, seed)
        source, target = (warp_image(image, inv, self.shape) for image in (source, target))
        return source, target, points, inv, folder

    def __getitem__(self, index):
        # Samplers assign exact aspect and landscape-style quotas at batch level.
        if isinstance(index, tuple):
            index, style, seed, include_neighbor = index
        else:
            stable = hashlib.blake2s(self.rows[index]["sample_id"].encode(), digest_size=4).digest()
            style = 0 if self.style is None else self.style
            seed, include_neighbor = int.from_bytes(stable, "big") ^ SEED, False
        source, target, points, inv, folder = self.frame(index, style, seed)
        masks = np.stack([warp_image(cv2.imread(str(folder / f"{name}.png"), cv2.IMREAD_GRAYSCALE),
                                     inv, self.shape, is_mask=True) for name in MASKS])
        if include_neighbor and index in self.neighbors:
            adjacent, adjacent_target, adjacent_points, _, _ = self.frame(self.neighbors[index], style, seed)
            valid_neighbor = True
        else:
            adjacent, adjacent_target, adjacent_points, valid_neighbor = source, target, points, False
        return dict(person=source, target=target, points=points, mask=masks, neighbor=adjacent,
                    neighbor_target=adjacent_target, neighbor_points=adjacent_points, temporal=valid_neighbor)


class FramingBatches:
    def __init__(self, data, batch_size, seed, epoch, phase, *, extreme_eligible=None):
        self.data, self.batch_size = data, batch_size
        self.seed, self.epoch, self.phase = seed, epoch, phase
        self.extreme_eligible = extreme_eligible

    def __len__(self):
        return math.ceil(len(self.data) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.data)))
        rng.shuffle(indices)
        n = len(indices)
        extreme, standard = round(n * .45), round(n * .35)
        styles = [0] * extreme + [1] * standard + [2] * (n - extreme - standard)
        rng.shuffle(styles)
        if self.extreme_eligible is not None:
            invalid = [i for i, index in enumerate(indices) if styles[i] == 0 and index not in self.extreme_eligible]
            available = [i for i, index in enumerate(indices) if styles[i] != 0 and index in self.extreme_eligible]
            if len(available) < len(invalid):
                raise ValueError("The training data cannot meet the chin-only crop quota")
            for missing, replacement in zip(invalid, available):
                styles[missing], styles[replacement] = styles[replacement], styles[missing]
        for start in range(0, n, self.batch_size):
            temporal = self.phase == "B" and (start // self.batch_size) % 5 == 0
            yield [(indices[i], styles[i], rng.randrange(2**30), temporal)
                   for i in range(start, min(start + self.batch_size, n))]


def tensors(batch, device):
    batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    for key in ("person", "target", "neighbor", "neighbor_target"):
        batch[key] = batch[key].permute(0, 3, 1, 2).float().div_(255)
    batch["mask"] = batch["mask"].float().div_(255)
    return batch


def add_bulk(person, points, mask, pose, probability=.45):
    """Corrupt only source cloth/arms and add exact erasure labels for synthetic fabric."""
    batch, _, h, w = person.shape
    fabric, _, _, erase, _ = mask.split(1, dim=1)
    device = person.device
    dtype = person.dtype
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                          torch.arange(w, device=device, dtype=dtype), indexing="ij")
    x, y = x[None, None], y[None, None]
    landmarks = points[..., :2] * points.new_tensor((w, h))
    span = torch.linalg.vector_norm(landmarks[:, 11] - landmarks[:, 12], dim=-1).clamp_min(1)
    starts = landmarks[:, [11, 12, 13, 14, 11]]
    ends = landmarks[:, [13, 14, 15, 16, 12]]
    body_axis = ends - starts
    dx, dy = body_axis[..., 0, None, None], body_axis[..., 1, None, None]
    px = x - starts[..., 0, None, None]
    py = y - starts[..., 1, None, None]
    progress = ((px * dx + py * dy) / (dx.square() + dy.square()).clamp_min(1)).clamp(0, 1)
    dist = (px - progress * dx).square() + (py - progress * dy).square()
    thickness = person.new_tensor((.135, .135, .095, .095, .11))[None, :] * span[:, None]
    thickness *= torch.empty((batch, 1), device=device).uniform_(1.4, 2.1)
    visibility = points[:, [11, 12, 13, 14, 11], 3].minimum(points[:, [13, 14, 15, 16, 12], 3])
    sleeves = ((thickness[..., None, None] - dist.clamp_min(.01).sqrt()) / 2 + .5).clamp(0, 1)
    sleeves = (sleeves * (visibility > .24)[..., None, None]).amax(1, keepdim=True)
    hand = landmarks[:, [15, 16, 19, 20]]
    far_enough = ((x - hand[..., 0, None, None]).square() + (y - hand[..., 1, None, None]).square()
                  > (.12 * span[:, None, None, None]).square())
    hands_visible = points[:, [15, 16, 19, 20], 3] > .24
    clear_hands = (far_enough | ~hands_visible[..., None, None]).all(1, keepdim=True)
    selected = torch.rand((batch, 1, 1, 1), device=device) < probability
    corruption = sleeves * (1 - fabric) * (1 - pose[:, 9:10]) * clear_hands * selected
    base = torch.empty((batch, 3, 1, 1), device=device).uniform_(.08, .39)
    noise = torch.randn_like(person[:, :1]) * .017
    fold = .032 * torch.sin(.037 * x + .023 * y) + .019 * torch.cos(.024 * x - .053 * y)
    plaid = .025 * (torch.sin(x * .48) * torch.sin(y * .43))
    shade = .09 * sleeves + fold + plaid + noise
    return torch.lerp(person, (base + shade).clamp(0, 1), corruption), torch.maximum(erase, corruption)
