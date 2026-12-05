"""Spatial contract shared by the offline sample builder and loopback service."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps

WIDTH, HEIGHT = 384, 576
POSE_FLOATS = 33 * 4


def crop_box(points, width, height):
    """Return an in-bounds portrait crop in coordinates of the source image."""
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (33, 4) or not np.isfinite(points).all():
        return None
    if min(points[11, 3], points[12, 3]) < .52:
        return None
    p = points.copy()
    p[:, :2] *= (width, height)
    shoulders = p[[11, 12], :2]
    center = shoulders.mean(axis=0)
    span = np.linalg.norm(shoulders[0] - shoulders[1])
    if span < width * .045:
        return None
    hips = p[[23, 24]]
    torso_height = np.clip(hips[:, 1].mean() - center[1], span * .63, span * 1.85)
    if min(hips[:, 3]) < .42:
        torso_height = span * 1.1
    wanted = max(span * 3.15, torso_height * 2.6)
    crop_height = min(round(wanted / 3) * 3, (height // 3) * 3, (width // 2) * 3)
    crop_width = crop_height * 2 // 3
    x = round(np.clip(center[0] - crop_width * .5, 0, width - crop_width))
    y = round(np.clip(center[1] - crop_height * .37, 0, height - crop_height))
    return x, y, crop_width, crop_height


def crop_landmarks(points, box, source_width, source_height):
    x, y, w, h = box
    result = np.asarray(points, dtype=np.float32).copy()
    result[:, 0] = (result[:, 0] * source_width - x) / w
    result[:, 1] = (result[:, 1] * source_height - y) / h
    result[:, 2] *= source_width / w
    return result


def canonical_garment(photo):
    rgba = photo.convert("RGBA")
    bbox = rgba.getchannel("A").getbbox()
    if bbox is None:
        raise ValueError("Garment alpha is empty")
    framed = ImageOps.contain(rgba.crop(bbox), (WIDTH * 9 // 10, HEIGHT * 9 // 10),
                              Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (WIDTH, HEIGHT))
    canvas.paste(framed, ((WIDTH - framed.width) // 2, (HEIGHT - framed.height) // 2))
    return canvas


@lru_cache(maxsize=4)
def border_feather(height, width):
    y, x = np.ogrid[:height, :width]
    return (np.clip(np.minimum(y, height - 1 - y) / 10, 0, 1) *
            np.clip(np.minimum(x, width - 1 - x) / 10, 0, 1)).astype(np.float32)


def canonical_garment_anchors(image):
    """Return canonical RS, LS, RH, LH corners from the alpha silhouette."""
    alpha = image.getchannel("A")
    x0, y0, x1, y1 = alpha.getbbox()
    bh = y1 - y0
    rows = np.asarray(alpha)[round(y0 + .58 * bh):round(y0 + .90 * bh)] > 96
    rows = rows[rows.any(axis=1)]
    if not len(rows):
        raise ValueError("Canonical garment has no fabric across the lower trunk")
    left = float(np.median(rows.argmax(axis=1)))
    right = float(np.median(rows.shape[1] - rows[:, ::-1].argmax(axis=1)))
    top, bottom = (y0 + .14 * bh) / image.height, (y1 - .03 * bh) / image.height
    left, right = left / image.width, right / image.width
    return np.array(((left, top), (right, top), (left, bottom), (right, bottom)), dtype=np.float32)
