"""Compact ROI, strict identity protection, and erased-region replacement."""

import cv2
import numpy as np

from engine.livemirror_engine import sized_maps
from training.agnostic_v52 import apache2_clothing_agnostic, hull_mask, in_frame


_IDENTITY_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_CLOTH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_BACKGROUND_BAND = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
_LAPLACE_NEIGHBORS = np.array(((0, 1, 0), (1, 0, 1), (0, 1, 0)), dtype=np.float32)


def _nearest_samples(mask):
    distance, labels = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5,
                                                       labelType=cv2.DIST_LABEL_PIXEL)
    pixels = np.zeros(int(labels.max()) + 1, dtype=np.intp)
    pixels[labels[mask]] = np.flatnonzero(mask)
    return distance, pixels[labels]


def _exterior_colors(rgb, reference, nearest):
    # Continue coherent lines in the original scene into the erasure. A
    # nearest-pixel fill alone bends straight features around a shoulder.
    weight = reference.astype(np.float32)
    visible = rgb.astype(np.float32) * weight[..., None]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    safe = cv2.erode(weight, _IDENTITY_KERNEL)
    dx = cv2.GaussianBlur(np.square(cv2.Sobel(gray, -1, 1, 0)) * safe, (0, 0), 5.)
    dy = cv2.GaussianBlur(np.square(cv2.Sobel(gray, -1, 0, 1)) * safe, (0, 0), 5.)
    ratio = (dy - dx) / (dy + dx + 64.)
    colors = rgb.reshape(-1, 3)[nearest].astype(np.float32)
    for direction, sigma in ((ratio, (14., 1.2)), (-ratio, (1.2, 14.))):
        confidence = np.maximum(direction.ravel()[nearest], 0.)
        support = cv2.GaussianBlur(weight, (0, 0), sigma[0], sigmaY=sigma[1])
        continuation = cv2.GaussianBlur(visible, (0, 0), sigma[0], sigmaY=sigma[1])
        continuation /= np.maximum(support[..., None], 1e-5)
        mix = confidence * np.clip(support * 10., 0., 1.)
        colors += mix[..., None] * (continuation - colors)
    return colors


def harmonic_background(old_rgb, new_rgb, background, reference):
    """Diffuse exterior color residuals over disconnected, disoccluded background."""
    colors = new_rgb.astype(np.float32)
    if not background.any() or not reference.any():
        return colors
    # Each inner boundary pixel is anchored to a real, visible exterior pixel.
    # Subtract the generated color at that inner point, not outside the edit.
    distance, nearest = _nearest_samples(reference)
    fixed = background & (distance <= 16.)
    if not fixed.any():
        return colors
    x, y, w, h = cv2.boundingRect(background.astype(np.uint8))
    region = np.s_[y:y + h, x:x + w]
    active = background[region]
    fixed_region = fixed[region]
    _, components = cv2.connectedComponents(active.astype(np.uint8), connectivity=4)
    connected = np.bincount(components[fixed_region], minlength=int(components.max()) + 1) > 0
    active = active & connected[components]
    fixed_rgb = _exterior_colors(old_rgb, reference, nearest)[fixed] - colors[fixed]
    boundary = np.zeros((h, w, 3), dtype=np.float32)
    boundary[fixed_region] = fixed_rgb
    _, seed = _nearest_samples(fixed_region)
    from_same_component = active & (components == components.ravel()[seed])
    residual = np.where(from_same_component[..., None], boundary.reshape(-1, 3)[seed], 0)
    # The generated-person edge has no flux. The exterior band keeps its
    # Dirichlet anchors while Laplace relaxation smooths the unknown interior.
    neighbors = cv2.filter2D(active.astype(np.float32), -1, _LAPLACE_NEIGHBORS, borderType=cv2.BORDER_CONSTANT)
    scale = np.divide(1., np.maximum(neighbors, 1.), dtype=np.float32)
    for _ in range(80):
        relaxed = cv2.filter2D(residual, -1, _LAPLACE_NEIGHBORS, borderType=cv2.BORDER_CONSTANT)
        relaxed *= scale[..., None]
        residual = np.where(fixed_region[..., None], boundary, relaxed)
        residual *= active[..., None]
    patch = colors[region]
    patch[active] = np.clip(patch[active] + residual[active], 0, 255)
    return colors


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


def apache2_clothing_agnostic_v53(rgb, parse, dwpose_dict, points33, *, source, hem_margin=.12):
    return apache2_clothing_agnostic(rgb, parse, dwpose_dict, points33,
                                     source=source, identity_keepout=strict_identity_keepout,
                                     protect_clipped_frame=True, hem_margin=hem_margin)


def agnostic_edit_matte(old_rgb, new_rgb, old_parse, new_parse, erased_mask, exclusion_mask, *,
                        return_rgb=False, background_max_edge=None):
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

    return alpha, match_disoccluded_background(old_rgb, new_rgb, old, new, erased, editable, new_person,
                                                max_edge=background_max_edge)


def match_disoccluded_background(old_rgb, new_rgb, old, new, erased, editable, new_person, *, max_edge=None):
    outside = (cv2.dilate(erased.astype(np.uint8), _BACKGROUND_BAND) != 0) & ~erased
    reference = outside & (old[..., 0] >= .60) & (new[..., 0] >= .60)
    background = editable & ~new_person
    if max_edge and max(background.shape) > max_edge and background.any() and reference.any():
        # Only extend the low-frequency scene residual at reduced resolution.
        # Preserve the full-resolution sample and matte around the garment.
        height, width = background.shape
        scale = max_edge / max(height, width)
        size = (max(1,round(width*scale)),max(1,round(height*scale)))
        def down(image):
            return cv2.resize(image,size,interpolation=cv2.INTER_AREA)
        src, dst = down(old_rgb), down(new_rgb)
        inside = down(background.astype(np.float32)) >= .35
        anchors = (down(reference.astype(np.float32)) >= .30) & ~inside
        residual = harmonic_background(src,dst,inside,anchors) - dst
        residual = cv2.resize(residual,(width,height),interpolation=cv2.INTER_LINEAR)
        result = new_rgb.astype(np.float32)
        result[background] = (result[background]+residual[background]).clip(0,255)
        return result
    return harmonic_background(old_rgb, new_rgb, background, reference)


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
