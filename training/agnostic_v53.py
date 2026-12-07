"""Compact ROI, strict identity protection, and erased-region replacement."""

import cv2
import numpy as np

from engine.livemirror_engine import sized_maps
from training.agnostic_v52 import apache2_clothing_agnostic, hull_mask, in_frame


_IDENTITY_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_CLOTH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def strict_identity_keepout(hair, skin, face, clothes, dwpose_dict, shoulder_y, span):
    height, width = clothes.shape
    face_core = (face >= .52) & (face > clothes + .05)
    hair_core = (hair >= .45) & (hair > clothes)
    core = face_core | hair_core
    expanded = cv2.dilate(core.astype(np.uint8), _IDENTITY_KERNEL) != 0
    face_hull = hull_mask(dwpose_dict.get("faces", []), height, width)
    y = np.arange(height)[:, None]
    upper_throat = (skin >= .58) & (clothes < .18) & (y < shoulder_y - .22 * span)
    return core | (expanded & (clothes < .25)) | (face_hull & ((clothes < .30) | (face > clothes))) | upper_throat


def apache2_clothing_agnostic_v53(rgb, parse, dwpose_dict, points33, *, source):
    return apache2_clothing_agnostic(rgb, parse, dwpose_dict, points33,
                                     source=source, identity_keepout=strict_identity_keepout)


def agnostic_edit_matte(old_rgb, new_rgb, old_parse, new_parse, erased_mask, exclusion_mask):
    """Composite rendered RGB; exclusion carries the same strict identity mask as erasure."""
    height, width = old_rgb.shape[:2]
    if new_rgb.shape != old_rgb.shape or erased_mask.shape != (height, width) or exclusion_mask.shape != (height, width):
        raise ValueError("V5.3 matte inputs must share a common pixel grid")
    old_clothes = sized_maps(old_parse, (width, height))[..., 4]
    new_clothes = sized_maps(new_parse, (width, height))[..., 4]
    old_dilated = cv2.dilate((old_clothes >= .22).astype(np.uint8), _CLOTH_KERNEL) != 0
    erased = erased_mask.astype(bool)
    editable = erased & ~exclusion_mask.astype(bool)
    mandatory = ((old_dilated | (new_clothes >= .22)) & erased).astype(np.float32)
    outward = cv2.GaussianBlur(mandatory, (7, 7), 1.4)
    return np.where(editable, np.maximum(mandatory, outward), 0)


def visible_roi_v53(parse, points, width, height):
    body = sized_maps(parse, (width, height))[..., 1:].sum(-1) > .35
    x, y, w, h = cv2.boundingRect(body.astype(np.uint8))
    bounds = []
    if w and h:
        bounds.extend(((x, y), (x + w, y + h)))
    span = 0.
    if points is not None:
        upper = points[11:17]
        visible = (upper[:, 3] > .35) & in_frame(upper[:, :2])
        pixels = upper[:, :2] * (width, height)
        bounds.extend(pixels[visible])
        if visible[:2].all():
            span = float(np.linalg.norm(pixels[0] - pixels[1]))
    if not bounds:
        return 0, 0, width, height
    left, top = np.min(bounds, axis=0)
    right, bottom = np.max(bounds, axis=0)
    pad_x = max(16, round(.08 * span))
    pad_top = max(16, round(.10 * span))
    pad_bottom = max(20, round(.14 * span))
    return (max(0, int(np.floor(left)) - pad_x), max(0, int(np.floor(top)) - pad_top),
            min(width, int(np.ceil(right)) + pad_x), min(height, int(np.ceil(bottom)) + pad_bottom))
