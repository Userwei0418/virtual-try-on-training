"""Apache-2.0 MediaPipe and pinned FASHN mask conditioning for upper-body try-on."""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import cv2
import numpy as np

from engine.livemirror_engine import sized_maps


@lru_cache(maxsize=4)
def load_mask_ops(source):
    # Import the pinned masks.py directly. Its parent package initializes the
    # optional SegFormer parser even when only the geometric functions are used.
    path = Path(source) / "preprocessing" / "masks.py"
    spec = spec_from_file_location("_v52_pinned_fashn_masks", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def in_frame(coords):
    return np.isfinite(coords).all(axis=-1) & ((coords >= 0) & (coords <= 1)).all(axis=-1)


def crop_points(points, box, width, height):
    x0, y0, x1, y1 = box
    local = points.copy()
    local[:, :2] = (local[:, :2] * (width, height) - (x0, y0)) / (x1 - x0, y1 - y0)
    return local


def hull_mask(coords, height, width, radius=0):
    mask = np.zeros((height, width), np.uint8)
    coords = np.asarray(coords, dtype=np.float32).reshape(-1, 2)
    coords = coords[in_frame(coords)]
    if len(coords) < 3:
        return mask.astype(bool)
    pixels = np.rint(coords * (width - 1, height - 1)).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pixels), 1)
    if radius:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        mask = cv2.dilate(mask, kernel)
    return mask.astype(bool)


def body_landmarks(dwpose_dict, points33):
    points = np.zeros((33, 4), np.float32) if points33 is None else points33.copy()
    bodies = dwpose_dict.get("bodies", {})
    indexed = np.asarray(bodies.get("subset", []))
    candidates = np.asarray(bodies.get("candidate", []))
    if indexed.size and candidates.size:
        for media, dw in ((11, 5), (12, 2), (13, 6), (14, 3), (15, 7), (16, 4), (23, 11), (24, 8)):
            index = int(indexed[0, dw])
            if points[media, 3] < .35 and 0 <= index < len(candidates) and in_frame(candidates[index, :2]):
                points[media] = (*candidates[index, :2], 0, .5)
    return points


def identity_keepout_v52(hair, skin, face, clothes, dwpose_dict, shoulder_y, span):
    height, width = clothes.shape
    identity = cv2.dilate(((hair >= .38) | (face >= .38)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    identity |= hull_mask(dwpose_dict.get("faces", []), height, width)
    y = np.arange(height)[:, None]
    identity |= (skin >= .55) & (clothes < .20) & (y < shoulder_y - .22 * span)
    return identity


def apache2_clothing_agnostic(rgb, parse, dwpose_dict, points33, *, source, identity_keepout=identity_keepout_v52,
                               protect_clipped_frame=False, hem_margin=.12):
    """Return gray RGB, the exact erased mask, and the identity/lower-body keepout."""
    height, width = rgb.shape[:2]
    background, hair, skin, face, clothes, _ = sized_maps(parse, (width, height)).transpose(2, 0, 1)
    points = body_landmarks(dwpose_dict, points33)
    valid = (points[:, 3] >= .35) & in_frame(points[:, :2])
    coords = points[:, :2] * (width - 1, height - 1)
    hips = bool(valid[23:25].all())
    shoulders = bool(valid[11:13].all())
    span = float(np.linalg.norm(coords[11] - coords[12])) if shoulders else .35 * width
    shoulder_y = coords[11:13, 1].mean() if shoulders else .28 * height
    if protect_clipped_frame and hips:
        hips = bool(points[23:25, 3].min() >= .65 and coords[23:25, 1].mean() - shoulder_y >= 1.05 * span)
    hip_y = coords[23:25, 1].mean() if hips else height
    y = np.arange(height)[:, None]

    corridors = np.zeros((height, width), np.uint8)
    radius = max(1, round(.16 * span))
    for start, end in ((11, 13), (13, 15), (12, 14), (14, 16)):
        if valid[start] and valid[end]:
            cv2.line(corridors, tuple(np.rint(coords[start]).astype(int)),
                     tuple(np.rint(coords[end]).astype(int)), 1, 2 * radius)
    if shoulders:
        shoulder_line = coords[11:13]
        lower = coords[23:25] if hips else shoulder_line + (0, 1.45 * span)
        polygon = np.rint(np.vstack((shoulder_line, lower[::-1]))).astype(np.int32)
        cv2.fillConvexPoly(corridors, polygon, 1)
    base = ((clothes >= .35) & (y <= hip_y + max(.10, hem_margin - .02) * span)) | (corridors.astype(bool) & (background <= .70))

    identity = identity_keepout(hair, skin, face, clothes, dwpose_dict, shoulder_y, span)
    hands = np.asarray(dwpose_dict.get("hands", []), dtype=np.float32).reshape(-1, 21, 2)
    hand_keepout = np.zeros_like(base)
    # DWpose orders left then right; MediaPipe wrist and finger IDs alternate sides.
    for side in range(2):
        hand = hands[side] if side < len(hands) else np.empty((0, 2))
        if in_frame(hand).sum() < 3:
            indices = np.arange(15 + side, 23, 2)
            hand = points[indices[valid[indices]], :2]
        hand_keepout |= hull_mask(hand, height, width, max(4, round(.055 * span)))
    exclusion = identity | (hand_keepout & ((skin >= .30) | (clothes < .35))) | (y > hip_y + hem_margin * span)
    if protect_clipped_frame:
        top = (y < shoulder_y) | (y < max(8, round(.03 * height)))
        exclusion |= (background >= .60) & (clothes < .18) & top

    if base.any():
        mask_ops = load_mask_ops(str(Path(source).resolve()))
        scale = height / 864.
        buffer_size = max(1, int(4 * scale))
        buffer_mask = mask_ops.dilate_mask(base, kernel=(buffer_size, buffer_size))
        bounded = mask_ops.create_bounded_mask(base)
        shoulder_row = int(np.floor(shoulder_y - .05 * span))
        if protect_clipped_frame and shoulder_row > 0:
            bounded[:shoulder_row] = False
        contour = mask_ops.create_contour_following_mask(base, brush_radius=max(1, int(18 * scale)))
        distance = cv2.distanceTransform((~contour).astype(np.uint8), cv2.DIST_L2, 5)
        hybrid = bounded & (contour | (distance <= 100. * scale))
        horizontal, vertical = int(33 * scale), int(16 * scale)
        workspace = mask_ops.asymmetric_dilate_mask(hybrid, left=horizontal, right=horizontal,
                                                   up=vertical, down=vertical)
        workspace |= buffer_mask
        if protect_clipped_frame:
            # Apply after the asymmetric dilation so lower rectangles cannot
            # spread above the shoulder boundary during that final inflation.
            workspace = np.where(y < shoulder_row, contour, workspace)
        final = workspace & ~exclusion
    else:
        final = base
    agnostic = rgb.copy()
    agnostic[final] = 127
    return agnostic, final, identity, exclusion
