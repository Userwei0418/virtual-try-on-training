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


class BottomAlignedCanvas:
    def __init__(self, resize, size):
        self.resize = resize
        self.width, self.height = size
        self.content = None

    def put(self, image, *, interpolation=None, remember=False, replicate=False):
        scaled = self.resize(image, interpolation=interpolation)
        h,w = scaled.shape[:2]
        left, top = (self.width-w)//2, self.height-h
        if remember:
            self.content = (left,top,left+w,top+h)
        border = cv2.BORDER_REPLICATE if replicate else cv2.BORDER_CONSTANT
        return cv2.copyMakeBorder(scaled,top,0,left,self.width-w-left,border,value=0)

    def unpad(self, image):
        return image.crop(self.content)


def cover_old_hem(original, edited, alpha, old_maps, exclusion, cloth, points):
    h, w = alpha.shape
    shoulders = points[11:13]
    if shoulders[:, 3].min() < .35:
        return edited
    xy = shoulders[:, :2] * (w, h)
    center, shoulder_y = xy.mean(0)
    span = float(np.linalg.norm(xy[0] - xy[1]))
    y, x = np.ogrid[:h, :w]
    torso = np.abs(x - center) <= .57 * span
    source = cv2.cvtColor(original, cv2.COLOR_RGB2HSV)
    result = cv2.cvtColor(edited, cv2.COLOR_RGB2HSV)
    old_fabric = (old_maps[..., 4] >= .14) & (old_maps[..., 2] < .47) & ~exclusion
    reference = old_fabric & torso & (y >= shoulder_y + .28 * span) & (y <= shoulder_y + .87 * span)
    reference &= source[..., 1] >= 95
    if reference.sum() < 48:
        return edited
    hue = int(np.argmax(np.bincount(source[..., 0][reference], minlength=180)))

    def hue_distance(image):
        gap = np.abs(image[..., 0].astype(np.int16) - hue)
        return np.minimum(gap, 180 - gap)

    source_color = (hue_distance(source) <= 14) & (source[..., 1] >= 73) & (source[..., 2] >= 25)
    result_hue = hue_distance(result)
    preserved = ((result_hue <= 15) & (result[..., 1] >= 85) & (result[..., 2] >= .61 * source[..., 2]))
    preserved |= alpha < .45
    search = old_fabric & torso & source_color & (y >= shoulder_y + .95 * span)
    # Anchor to a sustained row of residual source color. Isolated parser
    # pixels below a hand are insufficient evidence of the real hem.
    rows = np.flatnonzero((search & preserved).sum(axis=1) >= max(10, round(.13 * span)))
    if rows.size < 5:
        return edited
    top = int(rows[0])
    sample = cloth & torso & (y >= top - .18 * span) & (y <= top - .055 * span) & ~preserved
    if sample.sum() < 40:
        return edited
    color = np.median(edited[sample], axis=0)
    if color.max() > 83:
        return edited
    candidate = search & (y >= top - 12) & (y <= top + min(136., .64 * span))
    bright = (result_hue <= 14) & (result[..., 1] >= 52) & (result[..., 2] >= .49 * source[..., 2])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    nearby = cv2.dilate((candidate & (bright | (alpha < .8))).astype(np.uint8), kernel)
    cover = candidate & (nearby != 0)
    if not cover.any():
        return edited
    distance = cv2.distanceTransform(cover.astype(np.uint8), cv2.DIST_L2, 5)
    weight = .5 - .5 * np.cos(np.pi * np.clip(distance[cover] / 7., 0., 1.))
    luminance = source[..., 2][cover].astype(np.float32)
    shading = np.clip(luminance / max(20., float(np.median(luminance))), .67, 1.43)
    corrected = edited.copy()
    corrected[cover] = np.rint(edited[cover] * (1 - weight[:, None]) + color * (shading * weight)[:, None])
    alpha[cover] = np.maximum(alpha[cover], weight)
    return corrected


def clear_pale_collar(original, edited, alpha, old_maps, new_maps, exclusion, points):
    h, w = alpha.shape
    if points[11:13, 3].min() < .35:
        return edited
    shoulders = points[11:13, :2] * (w, h)
    cx, sy = shoulders.mean(0)
    span = float(np.linalg.norm(shoulders[0] - shoulders[1]))
    y, x = np.ogrid[:h, :w]
    neck = (abs(x-cx) <= .38*span) & (y >= sy-.42*span) & (y <= sy+.035*span)
    old_min = original.min(axis=2)
    pale = (old_min > 154) & (np.ptp(original, axis=2) < 48)
    stale = neck & pale & (old_maps[..., 4] >= .12) & ~exclusion
    if not stale.any():
        return edited
    red, green, blue = edited.astype(np.int16).transpose(2, 0, 1)
    skin = neck & (new_maps[..., 2] >= .55) & (new_maps[..., 4] < .27) & (red-blue >= 23) & (red-green >= 10)
    radius = max(5, min(23, round(.09*span)))
    kernel = (2*radius+1, 2*radius+1)
    count = cv2.boxFilter(skin.astype(np.float32),-1,kernel,normalize=False)
    local_top = (np.abs(x-cx) <= .38*span) & (y >= sy+.18*span) & (y <= sy+.48*span) & (new_maps[...,4] >= .38)
    if local_top.sum() < 32 or np.median(edited.max(axis=2)[local_top]) >= 140:
        return edited
    pale_output = (edited.min(axis=2) > 145) & (red-blue < 20)
    matches_source = np.max(np.abs(edited.astype(np.int16)-original),axis=2) <= 16
    cover = stale & (count >= 8) & ((new_maps[...,2] >= .35) | (pale_output & matches_source))
    if not cover.any():
        return edited
    remaining_white = cover & pale_output
    if remaining_white.any():
        weights = edited.astype(np.float32)*skin[...,None]
        skin_rgb = cv2.boxFilter(weights,-1,kernel,normalize=False)
        edited = edited.copy()
        edited[remaining_white] = np.rint(skin_rgb[remaining_white]/count[remaining_white,None]).astype(np.uint8)
    alpha[cover] = 1.
    return edited


def garment_finish(original, edited, alpha, old_maps, new_maps, exclusion, *, bottom_visible, points=None):
    """Keep a frame-edge garment continuous and blend the visible lower hem."""
    h,w = alpha.shape
    new_cloth = new_maps[...,4] >= .32
    old_cloth = old_maps[...,4] >= .30
    cloth = new_cloth & (alpha > .05)
    occupied = cloth.any(axis=0)
    if occupied.any():
        hem = h-1-np.argmax(cloth[::-1],axis=0)
        y = np.arange(h)[:,None]
        if bottom_visible:
            # Extend only a genuine garment contour already in the bottom band.
            columns = occupied & (hem >= h-12) & old_cloth[-1]
            extend = (y > hem) & columns & ~exclusion & old_cloth & (new_maps[...,4] >= .18)
            rows = np.arange(w)
            alpha[extend] = np.broadcast_to(alpha[hem,rows],alpha.shape)[extend]
        else:
            distance = cv2.distanceTransform(new_cloth.astype(np.uint8),cv2.DIST_L2,5)
            band = occupied & (hem >= .58*h)
            edge = band & cloth & ~old_cloth & (y >= hem-19)
            feather = np.clip(distance/16,0,1)
            alpha[edge] *= (.5-.5*np.cos(np.pi*feather[edge]))
        if points is not None:
            edited = cover_old_hem(original, edited, alpha, old_maps, exclusion, cloth, points)
    if points is not None:
        edited = clear_pale_collar(original, edited, alpha, old_maps, new_maps, exclusion, points)
    alpha[exclusion] = 0.
    if cloth.any() and old_cloth.any():
        # Estimate a scene gradient from the old garment and apply its
        # achromatic gain, preserving the sample garment's hue and print.
        gray = cv2.cvtColor(original,cv2.COLOR_RGB2GRAY).astype(np.float32)
        mask = old_cloth.astype(np.float32)
        weighted = cv2.resize(gray*mask,(12,12),interpolation=cv2.INTER_AREA)
        weight = cv2.resize(mask,(12,12),interpolation=cv2.INTER_AREA)
        reference = max(25.,float(np.median(gray[old_cloth])))
        light = (weighted + .15*reference) / (weight+.15)
        gain = cv2.resize(np.clip(light/reference,.92,1.08),(w,h),interpolation=cv2.INTER_LINEAR)
        pixels = edited[cloth].astype(np.float32)
        correction = gain[cloth,None]
        # Infer subtle ambient tint from skin visible in both images. Apply
        # it only to near-neutral cloth and leave colored prints achromatic.
        skin = (old_maps[...,2] >= .65) & (new_maps[...,2] >= .65) & ~old_cloth
        if skin.sum() >= 48:
            old_color = np.median(original[skin],axis=0)
            new_color = np.median(edited[skin],axis=0)
            channel_gain = (old_color+24.)/(new_color+24.)
            tint = np.clip(channel_gain/channel_gain.mean(),.98,1.02)-1.
            neutral = np.clip(1.-np.ptp(pixels,axis=1)/36.,0.,1.)
            correction = np.clip(correction*(1.+neutral[:,None]*tint),.92,1.08)
        changed = edited.copy()
        changed[cloth] = np.rint(pixels*correction).clip(0,255).astype(np.uint8)
        return changed
    return edited
