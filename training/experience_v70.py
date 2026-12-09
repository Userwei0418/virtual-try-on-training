"""Local clothing edits and framing for the desktop try-on experience."""

import cv2
import numpy as np


LONG_TOPS = {"long_sleeve_tee", "hoodie_sweatshirt", "jacket_coat"}
LOW_NECK = {"tshirt", "tank_top", "polo", "shirt_blouse"}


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


def localized_erasure(maps, points, keepout, sleeve, category):
    background, hair, skin, face, clothes, accessories = maps
    h, w = clothes.shape
    xy = points[:, :2]*np.float32((w-1,h-1))
    valid = (points[:,3] >= .38) & ((points[:,:2] >= 0) & (points[:,:2] <= 1)).all(axis=1)
    arm, collar = np.zeros((2,h,w),dtype=np.uint8)
    if not valid[11:13].all():
        return arm.astype(bool), collar.astype(bool)
    center = xy[11:13].mean(0)
    span = float(np.linalg.norm(xy[11]-xy[12]))
    if span < 20:
        return arm.astype(bool), collar.astype(bool)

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
    if category in LOW_NECK or sleeve == "sleeveless":
        neck = center - np.float32((0,.16*span))
        cv2.ellipse(collar,pixel(neck),(max(1,round(.35*span)),max(1,round(.26*span))),0,0,360,1,-1)
        # A collar candidate must rise above the shoulder line.
        collar[max(0, int(np.ceil(center[1]-.015*span))):] = 0
    safe = ~keepout & (background < .58) & (hair < .38) & (face < .38) & (accessories < .44) & ~((skin >= .48) & (clothes < .45))
    rim = max(1,round(.027*span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rim+1,2*rim+1))
    def expand(region):
        fabric = region.astype(bool) & (clothes >= .30)
        return (cv2.dilate(fabric.astype(np.uint8),kernel)!=0) & safe
    return expand(arm), expand(collar)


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

    def put(self, image, *, interpolation=None, remember=False):
        scaled = self.resize(image, interpolation=interpolation)
        h,w = scaled.shape[:2]
        left, top = (self.width-w)//2, self.height-h
        if remember:
            self.content = (left,top,left+w,top+h)
        return cv2.copyMakeBorder(scaled,top,0,left,self.width-w-left,cv2.BORDER_CONSTANT,value=0)

    def unpad(self, image):
        return image.crop(self.content)


def garment_finish(original, edited, alpha, old_maps, new_maps, exclusion, *, bottom_visible):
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
