"""Local clothing edits and framing for the desktop try-on experience."""

import cv2
import numpy as np


LONG_TOPS = {"long_sleeve_tee", "hoodie_sweatshirt", "jacket_coat"}


def sleeve_type(cloth, category):
    if category == "tank_top":
        return "sleeveless"
    if category in LONG_TOPS:
        return "long_sleeve"
    if category == "tshirt":
        return "short_sleeve"
    alpha = cloth.convert("RGBA").getchannel("A")
    bounds = alpha.point(lambda a: 255 if a >= 127 else 0).getbbox()
    if bounds is None:
        return "short_sleeve"
    mask = np.asarray(alpha.crop(bounds).resize((96, 96))) >= 128
    # The lower side bands distinguish hanging sleeves from a narrower trunk.
    sides = mask[:, np.r_[6:23, 73:90]]
    upper, middle, low = (float(sides[start:end].mean()) for start,end in ((18,39),(45,68),(70,88)))
    if upper >= .29 and middle >= .40 and low >= .27:
        return "long_sleeve"
    if category in {"upload", "unknown"} and upper < .19 and mask[45:80, 32:64].mean() >= .60:
        return "sleeveless"
    return "short_sleeve"


def localized_erasure(maps, points, keepout, sleeve):
    background, hair, skin, face, clothes, accessories = maps
    h, w = clothes.shape
    xy = points[:, :2]*np.float32((w-1,h-1))
    valid = (points[:,3] >= .38) & ((points[:,:2] >= 0) & (points[:,:2] <= 1)).all(axis=1)
    arm = np.zeros((h,w),dtype=np.uint8)
    if not valid[11:13].all():
        return arm.astype(bool)
    span = float(np.linalg.norm(xy[11]-xy[12]))
    if span < 20:
        return arm.astype(bool)

    def pixel(point):
        return tuple(np.rint(point).astype(int))

    for shoulder, elbow, wrist in ((11,13,15),(12,14,16)):
        if sleeve == "long_sleeve":
            break
        if not valid[elbow]:
            continue
        if valid[wrist]:
            probe = xy[elbow] + np.linspace(.15,.86,9)[:,None]*(xy[wrist]-xy[elbow])
            x,y = np.rint(probe).astype(int).T
            old_coverage = float(clothes[y,x].mean())
            if sleeve == "sleeveless" or old_coverage >= .30:
                cv2.line(arm,pixel(xy[elbow]),pixel(xy[wrist]),1,max(4,round(.30*span)))
        else:
            x,y = pixel(xy[elbow])
            radius = max(2,round(.065*span))
            old_coverage = float(clothes[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1].mean())
        if sleeve == "sleeveless" or old_coverage >= .30:
            start = xy[shoulder] + (.08 if sleeve == "sleeveless" else .60)*(xy[elbow]-xy[shoulder])
            cv2.line(arm,pixel(start),pixel(xy[elbow]),1,max(4,round(.32*span)))
    safe = ~keepout & (background < .58) & (hair < .38) & (face < .38) & (accessories < .44) & ~((skin >= .48) & (clothes < .45))
    y, x = np.ogrid[:h, :w]
    center = xy[11:13].mean(0)
    safe &= ~((y < center[1] + .06*span) & (np.abs(x-center[0]) < .35*span))
    rim = max(1,round(.027*span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rim+1,2*rim+1))
    fabric = (arm != 0) & (clothes >= .30)
    return (cv2.dilate(fabric.astype(np.uint8),kernel)!=0) & safe


def retained_sleeve(new_maps, erased):
    if erased.sum() < 128:
        return False
    visible = new_maps[erased]
    return bool((visible[:, 4] >= .40).mean() > .52 and (visible[:, 2] >= .45).mean() < .24)


def neckline_alpha_support(source, old_maps, new_maps, points, exclusion, identity):
    """Admit generated neck skin where the source parser split a pale collar."""
    height, width = source.shape[:2]
    if points[[9, 10, 11, 12], 3].min() < .35:
        return np.zeros((height, width), dtype=bool)
    shoulders = points[11:13, :2] * (width, height)
    cx, sy = shoulders.mean(axis=0)
    span = np.linalg.norm(shoulders[0] - shoulders[1])
    below_mouth = points[9:11, 1].max() * height + .10 * span
    y, x = np.ogrid[:height, :width]
    neck = ((np.abs(x - cx) < .38 * span) & (y >= max(below_mouth, sy - .44 * span))
            & (y <= sy + .02 * span))
    pale = (source.min(axis=2) > 160) & (np.ptp(source, axis=2) < 42)
    apparel = (old_maps[..., 4] >= .22) | (old_maps[..., 5] >= .18)
    candidate = neck & pale & (old_maps[..., 2] < .25) & (new_maps[..., 2] >= .65) & ~identity
    confirmed = candidate & apparel & ~exclusion
    # A narrow connected collar edge can be misread as background above the
    # shoulders. Keep hard face protection and actual source skin intact.
    radius = max(2, round(.05 * span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    connected = cv2.dilate(confirmed.astype(np.uint8), kernel) != 0
    rim = (candidate & connected & (old_maps[..., 0] >= .60)
           & (old_maps[..., 1] < .15) & (old_maps[..., 3] < .15))
    return confirmed | rim


def garment_finish(original, edited, alpha, old_maps, new_maps, exclusion, *, bottom_visible):
    """Keep edge continuity and apply one achromatic garment gain."""
    height, width = alpha.shape
    new_cloth = new_maps[..., 4] >= .32
    old_cloth = old_maps[..., 4] >= .30
    cloth = new_cloth & (alpha > .05) & ~exclusion
    occupied = cloth.any(axis=0)
    if occupied.any():
        hem = height - 1 - np.argmax(cloth[::-1], axis=0)
        y = np.arange(height)[:, None]
        if bottom_visible:
            columns = occupied & (hem >= height - 12) & old_cloth[-1]
            extend = (y > hem) & columns & ~exclusion & old_cloth & (new_maps[..., 4] >= .18)
            alpha[extend] = np.broadcast_to(alpha[hem, np.arange(width)], alpha.shape)[extend]
        else:
            distance = cv2.distanceTransform(new_cloth.astype(np.uint8), cv2.DIST_L2, 5)
            band = occupied & (hem >= .58 * height)
            edge = band & cloth & ~old_cloth & (y >= hem - 19)
            feather = np.clip(distance[edge] / 16, 0, 1)
            alpha[edge] *= .5 - .5 * np.cos(np.pi * feather)
    alpha[exclusion] = 0.

    skin = (old_maps[..., 2] >= .65) & (new_maps[..., 2] >= .65) & ~old_cloth & ~exclusion
    if not cloth.any() or skin.sum() < 48:
        return edited
    # Shared skin separates room exposure from differences in garment color.
    old_light = np.median(cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)[skin])
    new_light = np.median(cv2.cvtColor(edited, cv2.COLOR_RGB2GRAY)[skin])
    gain = np.clip((old_light + 24.) / (new_light + 24.), .96, 1.04)
    adjusted = edited.copy()
    adjusted[cloth] = np.rint(edited[cloth] * gain).clip(0, 255).astype(np.uint8)
    return adjusted
