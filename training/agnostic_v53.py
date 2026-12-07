"""Compact ROI, strict identity protection, and erased-region replacement."""

import cv2
import numpy as np

from engine.livemirror_engine import sized_maps
from training.agnostic_v52 import apache2_clothing_agnostic, hull_mask, in_frame


_IDENTITY_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_CLOTH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_BACKGROUND_BAND = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))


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
                                     source=source, identity_keepout=strict_identity_keepout, protect_clipped_frame=True)


def agnostic_edit_matte(old_rgb, new_rgb, old_parse, new_parse, erased_mask, exclusion_mask, *, return_rgb=False):
    """Build the alpha matte and optionally return the background-matched RGB for compositing."""
    height, width = old_rgb.shape[:2]
    if new_rgb.shape != old_rgb.shape or erased_mask.shape != (height, width) or exclusion_mask.shape != (height, width):
        raise ValueError("V5.3 matte inputs must share a common pixel grid")
    old = sized_maps(old_parse, (width, height))
    new = sized_maps(new_parse, (width, height))
    old_dilated = cv2.dilate((old[..., 4] >= .25).astype(np.uint8), _CLOTH_KERNEL) != 0
    erased = erased_mask.astype(bool)
    exclusion = exclusion_mask.astype(bool)
    editable = erased & ~exclusion
    new_person = (new[..., 1:].sum(axis=-1) >= .35) | (new[..., 4] >= .25)
    core = (old_dilated | (new[..., 4] >= .25) | (new[..., 2] >= .35)) & editable
    alpha = np.zeros((height, width), dtype=np.float32)
    if core.any():
        d_core = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        d_out = cv2.distanceTransform(editable.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        t = np.clip(np.divide(d_out, np.maximum(d_core + d_out, 1e-4)), 0, 1)
        alpha = np.where(editable, .5 - .5 * np.cos(np.pi * t), 0).astype(np.float32)
        alpha[core] = 1.
        if exclusion.any():
            d_keep = cv2.distanceTransform((~exclusion).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            fringe = editable & ~core & new_person & (d_keep < 3)
            alpha[fringe] = np.minimum(alpha[fringe], .5 - .5 * np.cos(np.pi * d_keep[fringe] / 3))
    if not return_rgb:
        return alpha

    outside = (cv2.dilate(erased.astype(np.uint8), _BACKGROUND_BAND) != 0) & ~erased
    reference = (outside & (old[..., 0] >= .60) & (new[..., 0] >= .60)).astype(np.float32)
    background = editable & ~new_person
    colors = new_rgb.astype(np.float32)
    if core.any() and reference.any() and background.any():
        # A correctly preserved exterior has near-zero old/new difference.
        # Compare that observed band with the regenerated side of the seam.
        inner = (background & (d_out <= 16)).astype(np.float32)
        if inner.any():
            def local_mean(pixels, support):
                weights = cv2.GaussianBlur(support, (0, 0), 22)
                sums = cv2.GaussianBlur(pixels * support[..., None], (0, 0), 22)
                return sums / np.maximum(weights[..., None], 1e-4), weights

            exterior, outside_support = local_mean(old_rgb.astype(np.float32), reference)
            interior, inside_support = local_mean(colors, inner)
            support = np.minimum(outside_support, inside_support)
            weight = np.clip(support[background] / .04, 0, 1)
            weight = weight * weight * (3 - 2 * weight)
            offset = np.clip(exterior[background] - interior[background], -28, 28)
            colors[background] = np.clip(colors[background] + weight[:, None] * offset, 0, 255)
    return alpha, colors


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
