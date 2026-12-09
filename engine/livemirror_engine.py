"""Asynchronous FASHN keyframes and per-frame CPU optical-flow composition."""
from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import InitVar, dataclass, field
from functools import lru_cache
import logging
import os
import struct
import sys
from pathlib import Path
import threading
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image


FLOW_SIZE = (320, 180)
PARSE_FLOW_SIZE = (160, 90)
FADE_FRAMES = 5
MAX_RESIDUAL_PX = 8.
ARM_REFRESH = .08
AGNOSTIC_MEDIA = "application/x-virtual-try-on-v53"
log = logging.getLogger(__name__)


@dataclass(slots=True)
class Keyframe:
    gray: np.ndarray
    premultiplied: np.ndarray
    alpha: np.ndarray
    sequence: int
    elapsed_ms: float
    ready_at: float
    generated: bool = True
    pose_aligned: bool = False
    points_k: np.ndarray | None = field(default=None, repr=False)
    queued_at: float | None = None
    sample_ms: float | None = None
    premultiplied_rgba: np.ndarray = field(init=False, repr=False)
    support: tuple[int, int, int, int] = field(init=False, repr=False)
    frame_shape: tuple[int, int] = field(init=False, repr=False)
    storage_origin: tuple[int, int] = field(default=(0, 0), init=False, repr=False)
    cropped_storage: bool = field(default=False, init=False, repr=False)
    tracking_alpha16: np.ndarray | None = field(default=None, init=False, repr=False)
    articulation: object = field(default=None, init=False, repr=False)
    sleeve_fallback: bool = field(default=False, init=False)
    face_alpha: float | None = None
    storage: InitVar[np.ndarray | None] = None
    bounds: InitVar[tuple[int, int, int, int] | None] = None

    def __post_init__(self, storage, bounds):
        self.premultiplied_rgba = (storage if storage is not None else
                                   np.concatenate((self.premultiplied, self.alpha[..., None]), axis=2))
        self.premultiplied = self.premultiplied_rgba[..., :3]
        self.alpha = self.premultiplied_rgba[..., 3]
        self.frame_shape = self.alpha.shape
        if bounds is None:
            x, y, width, height = cv2.boundingRect(cv2.compare(self.alpha, 0., cv2.CMP_GT))
            bounds = (x, y, x + width, y + height)
        self.support = bounds

    def compact_for_tracking(self, background=None, *, alpha16=False, crop=False):
        if self.premultiplied_rgba.dtype == np.uint8:
            return self
        x0, y0, x1, y1 = self.support
        if crop:
            region = np.s_[y0:y1, x0:x1]
            self.premultiplied_rgba = self.premultiplied_rgba[region]
            self.premultiplied = self.premultiplied[region]
            self.alpha = self.alpha[region]
            self.storage_origin = (x0, y0)
            self.cropped_storage = True
            if background is not None:
                background = background[region]
        if alpha16:
            coverage = self.alpha if crop else self.alpha[y0:y1, x0:x1]
            self.tracking_alpha16 = np.rint(coverage * 65535.).astype(np.uint16)
        pixels = self.premultiplied_rgba
        packed = cv2.convertScaleAbs(pixels, alpha=255.) if pixels.size else np.empty(pixels.shape, np.uint8)
        if packed.size and not alpha16 and background is not None:
            # Keep the visible color stable over the captured background
            # when coverage and premultiplied RGB round to byte values.
            adjustment = (packed[..., 3].astype(np.float32) / 255. - self.alpha)[..., None]
            corrected = np.rint(self.premultiplied * 255. + adjustment * background)
            packed[..., :3] = np.clip(corrected, 0, packed[..., 3:4]).astype(np.uint8)
        self.premultiplied_rgba = packed
        self.premultiplied = packed[..., :3]
        self.alpha = packed[..., 3]
        if packed.size and not alpha16:
            x, y, width, height = cv2.boundingRect(self.alpha)
            x += self.storage_origin[0]
            y += self.storage_origin[1]
            self.support = x, y, x + width, y + height
        return self

    def affine_layer(self, transform, size):
        local = transform.copy()
        local[:, 2] += local[:, :2] @ self.storage_origin
        layer = cv2.warpAffine(self.premultiplied_rgba, local, size)
        if self.tracking_alpha16 is not None and self.tracking_alpha16.size:
            local = transform.copy()
            local[:, 2] += local[:, :2] @ self.support[:2]
            coverage = cv2.warpAffine(self.tracking_alpha16, local, size)
            cv2.insertChannel(cv2.convertScaleAbs(coverage, alpha=1. / 257.), layer, 3)
        return layer

    def remap_layer(self, source_x, source_y=None, *, local=False):
        if self.cropped_storage:
            if not local and source_y is None:
                source_x = cv2.subtract(source_x, (*self.storage_origin, 0, 0))
            elif not local:
                ox, oy = self.storage_origin
                source_x, source_y = source_x - ox, source_y - oy
            fixed, fractions = cv2.convertMaps(source_x, source_y, cv2.CV_16SC2)
            layer = cv2.remap(self.premultiplied_rgba, fixed, fractions, cv2.INTER_LINEAR)
        else:
            layer = cv2.remap(self.premultiplied_rgba, source_x, source_y, cv2.INTER_LINEAR)
        if self.tracking_alpha16 is not None and self.tracking_alpha16.size:
            if self.cropped_storage:
                coverage = cv2.remap(self.tracking_alpha16, fixed, fractions, cv2.INTER_LINEAR)
            else:
                x0, y0, _, _ = self.support
                if source_y is None:
                    source_x, source_y = cv2.split(source_x)
                coverage = cv2.remap(self.tracking_alpha16, source_x - x0, source_y - y0, cv2.INTER_LINEAR)
            cv2.insertChannel(cv2.convertScaleAbs(coverage, alpha=1. / 257.), layer, 3)
        return layer


@dataclass(frozen=True, slots=True)
class TrackingFrame:
    key: Keyframe
    previous: Keyframe | None
    blend: float
    opacity: float
    live_pose: np.ndarray | None
    refreshing: bool


@lru_cache(maxsize=1)
def unpremultiply_lut():
    values = np.arange(256, dtype=np.float32)
    alpha = values[:, None]
    colors = np.rint(values[None, :] * (255. / np.maximum(alpha, 1.)))
    colors[0] = 0
    return np.clip(colors, 0, 255).astype(np.uint8)


def create_dis():
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)


def sized_maps(masks, size):
    return np.clip(cv2.resize(masks.transpose(1, 2, 0), size, interpolation=cv2.INTER_LINEAR), 0, 1)


def visible_roi(parse, points, width, height):
    people = sized_maps(parse, (width, height))[..., 1:].sum(-1) > .35
    ys, xs = np.where(people)
    if len(xs):
        left, right = float(xs.min()), float(xs.max() + 1)
        top, bottom = float(ys.min()), float(ys.max() + 1)
    else:
        left, top, right, bottom = 0, 0, width, height
    arms = points[[11, 12, 13, 14, 15, 16]] if points is not None else np.empty((0, 4))
    arms = arms[arms[:, 3] > .35]
    if len(arms):
        axes = np.clip(arms[:, :2], 0, 1) * [width, height]
        minimum, maximum = axes.min(0), axes.max(0)
        left, top = min(left, minimum[0]), min(top, minimum[1])
        right, bottom = max(right, maximum[0]), max(bottom, maximum[1])
    pad_x, pad_y = .18 * (right - left), .18 * (bottom - top)
    l, t, r, b = (max(0, int(left - pad_x)), max(0, int(top - pad_y)),
                   min(width, int(np.ceil(right + pad_x))), min(height, int(np.ceil(bottom + pad_y))))
    return (l, t, r, b) if r - l >= width * .15 and b - t >= height * .15 else (0, 0, width, height)


def in_frame_landmarks(points):
    coords = points[:, :2]
    return (points[:, 3] >= .35) & np.isfinite(coords).all(axis=1) & ((coords >= 0) & (coords <= 1)).all(axis=1)


def body_context(points, width, height):
    visible = in_frame_landmarks(points)
    xy = points[:, :2] * (width, height)
    span = float(np.linalg.norm(xy[11]-xy[12]))
    shoulder_y = float(xy[11:13, 1].mean())
    depth = float((height-shoulder_y) / max(span, 1))
    elbows = int(visible[13:15].sum())
    chest = bool(visible[11:13].all() and points[11:13, 3].min() >= .45
                 and span >= 55 * min(width, height) / 720 and depth >= .50)
    return {"shoulder_span_px": span, "shoulder_y_px": shoulder_y, "below_shoulder_spans": depth,
            "chest_up_supported": chest,
            "visible_elbows": elbows, "half_body_supported": bool(visible[11:13].all() and span >= 20
                                                                     and depth >= .85 and elbows >= 1)}


def half_body_roi(parse, points, width, height, *, preserve_hem=True, chest_up=False):
    from training.agnostic_v53 import visible_roi_v53

    left, top, right, bottom = visible_roi_v53(parse, points, width, height)
    if points is None:
        return left, top, right, bottom
    context = body_context(points, width, height)
    visible = in_frame_landmarks(points)
    xy = points[:, :2] * (width, height)
    span = context["shoulder_span_px"]
    upper = xy[:17][visible[:17]]
    if not len(upper) or not span:
        return left, top, right, bottom
    left = min(left, int(np.floor(upper[:, 0].min() - .09*span)))
    right = max(right, int(np.ceil(upper[:, 0].max() + .09*span)))
    top = min(top, int(np.floor(upper[:, 1].min() - .10*span)))
    # Limit long full-body source files to the hips while preserving available elbow context.
    torso_bottom = max(float(upper[:, 1].max()) + .12*span, context["shoulder_y_px"] + 1.55*span)
    if visible[23:25].all():
        torso_bottom = max(torso_bottom, float(xy[23:25, 1].max()) + .12*span)
    if preserve_hem:
        reliable_hips = visible[23:25].all() and points[23:25, 3].min() >= .65 and (
            xy[23:25, 1].mean() - context["shoulder_y_px"] >= 1.05*span)
        torso_bottom = max(torso_bottom, float(xy[23:25, 1].max()) + .50*span) if reliable_hips else height
    if chest_up and context["chest_up_supported"] and not context["half_body_supported"]:
        center_x = xy[11:13, 0].mean()
        left = min(left, int(np.floor(center_x - 1.22 * span)))
        right = max(right, int(np.ceil(center_x + 1.22 * span)))
        torso_bottom = height
    return max(0, left), max(0, top), min(width, right), min(height, int(np.ceil(torso_bottom)))


def semantic_pose(parse):
    """Estimate two shoulder anchors from the visible garment when pose has lost the face."""
    cloth = (parse[4] > .38).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cloth)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < cloth.size * .06:
        return None
    y, x = np.where(labels == largest)
    lo, hi = np.percentile(y, (5, 90))
    upper = y <= lo + .3 * (hi - lo)
    if not upper.any():
        return None
    xmin, xmax = np.percentile(x[upper], (6, 94))
    w, h = cloth.shape[1], cloth.shape[0]
    if (xmax - xmin) / w < .15:
        return None
    center = (xmin + xmax + 1) / (2 * w)
    radius = (xmax - xmin) / w * .37
    y = (lo + .13 * (hi - lo) + .5) / h
    pose = np.zeros((33, 4), dtype=np.float32)
    pose[11] = (center + radius, y, 0., .36)
    pose[12] = (center - radius, y, 0., .36)
    return pose


def face_keepout(parse):
    identity = np.maximum(parse[..., 1], parse[..., 3])
    opaque = (identity >= .50).astype(np.float32)
    dilated = cv2.dilate(opaque, np.ones((5, 5), dtype=np.uint8))
    return np.maximum(identity, dilated)


def forearm_keepout(parse, points, width, height, *, skin_only=False, bounds=None):
    """Protect visible live forearm skin that crosses a tracked garment patch."""
    if points is None or points[11:13, 3].min() < .35:
        return None
    skin_confidence = parse if skin_only else parse[2]
    ph, pw = skin_confidence.shape
    pixel_points = np.rint(points[:, :2] * (pw, ph)).astype(int)
    span = np.linalg.norm(pixel_points[11] - pixel_points[12])
    corridor = np.zeros((ph, pw), dtype=np.uint8)
    for elbow, wrist in ((13, 15), (14, 16)):
        if min(points[elbow, 3], points[wrist, 3]) >= .40:
            cv2.line(corridor, tuple(pixel_points[elbow]), tuple(pixel_points[wrist]), 1,
                     max(3, round(span * .23)))
    if not corridor.any():
        return None
    skin = np.clip((skin_confidence - .57) / .28, 0, 1) * corridor
    return resize_mask(skin, width, height, bounds)


def edit_matte(old_rgb, new_rgb, old_parse, new_parse):
    old = sized_maps(old_parse, (old_rgb.shape[1], old_rgb.shape[0]))
    new = sized_maps(new_parse, (old_rgb.shape[1], old_rgb.shape[0]))
    clothes = np.maximum(old[..., 4], new[..., 4])
    context = cv2.dilate((clothes >= .19).astype(np.float32), np.ones((15, 15), np.uint8))
    diff = cv2.absdiff(old_rgb, new_rgb).mean(axis=-1) / 255
    significant = np.clip((diff - .05) / .14, 0, 1)
    semantic = np.clip((clothes - .11) / .63, 0, 1)
    combined = np.maximum(semantic, context * significant)
    alpha = cv2.GaussianBlur(combined.astype(np.float32), (5, 5), 1.05)
    protect = face_keepout(old)
    alpha *= 1 - protect
    return np.where(alpha < .016, 0, alpha).astype(np.float32)


def extend_garment_edge(rgb, alpha, parse):
    cloth = cv2.resize(parse[4], (alpha.shape[1], alpha.shape[0]))
    garment = (cloth >= .50) & (alpha >= .88)
    interior = cv2.erode(garment.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    count = cv2.boxFilter(interior.astype(np.float32), -1, (5, 5), normalize=False)
    band = (alpha > 0) & ~garment & (cloth >= .15) & (count > 0)
    if band.any():
        rgb = rgb.copy()
        neighbors = cv2.boxFilter(rgb.astype(np.float32) * interior[..., None], -1, (5, 5), normalize=False)
        rgb[band] = np.rint(neighbors[band] / count[band, None]).astype(np.uint8)
    return rgb


def outside_person(parse):
    """Clip the outer silhouette while keeping parser holes inside the torso filled."""
    silhouette = (parse[0] < .55).astype(np.uint8)
    if not silhouette.any():
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    component = max(contours, key=cv2.contourArea)
    if cv2.contourArea(component) < silhouette.size * .04:
        return None
    silhouette.fill(0)
    cv2.drawContours(silhouette, [component], 0, 1, cv2.FILLED)
    expanded = cv2.dilate(silhouette, kernel).astype(np.float32)
    return 1. - cv2.GaussianBlur(expanded, (5, 5), 1.)


def torso_transform(reference, live, width, height):
    """Map the capture torso to the live torso, even when both hips are offscreen."""
    identity = np.eye(2, 3, dtype=np.float32)
    if reference is None or live is None or min(reference[11:13, 3].min(), live[11:13, 3].min()) < .35:
        return identity, float("inf")
    scale = np.array((width, height), np.float32)
    old = reference[[11, 12], :2] * scale
    new = live[[11, 12], :2] * scale
    u, v = old[1] - old[0], new[1] - new[0]
    span, live_span = np.linalg.norm(u), np.linalg.norm(v)
    if min(span, live_span) < width * .06:
        return identity, float("inf")
    cosine = np.dot(u, v) / (span * live_span)
    sine = (u[0] * v[1] - u[1] * v[0]) / (span * live_span)
    if cosine < .50:
        return identity, float("inf")
    rotation = np.array(((cosine, -sine), (sine, cosine)), dtype=np.float32)
    linear = rotation * np.clip(live_span / span, .45, 2.25)
    old_center, new_center = old.mean(0), new.mean(0)
    if min(reference[23:25, 3].min(), live[23:25, 3].min()) >= .50:
        old_depth = reference[23:25, :2].mean(0) * scale - old_center
        new_depth = live[23:25, :2].mean(0) * scale - new_center
        if old_depth[1] > .30 * span and new_depth[1] > .30 * live_span:
            old_basis = np.column_stack((u, old_depth))
            if abs(np.linalg.det(old_basis)) > .20 * span**2:
                affine = np.column_stack((v, new_depth)) @ np.linalg.inv(old_basis)
                relative = np.linalg.solve(linear, affine)
                if np.max(np.abs(relative - np.eye(2))) <= .24:
                    linear = affine
    transform = np.column_stack((linear, new_center - linear @ old_center))
    motion = np.linalg.norm(new - old, axis=1).max() / live_span
    return transform, motion


def limbs_moved(reference, live, size):
    if reference is None or live is None:
        return False
    old, new = reference[11:17], live[11:17]
    valid = (new[:, 3] >= .40) & (old[:, 3] >= .40)
    span = np.linalg.norm((new[0, :2] - new[1, :2]) * size)
    distance = np.linalg.norm((new[:, :2] - old[:, :2]) * size, axis=1)
    new_visible_arm = (new[2:, 3] >= .55) & (old[2:, 3] < .35)
    return bool(span >= .06 * size[0] and (np.any(valid & (distance > ARM_REFRESH * span)) or new_visible_arm.any()))


def blend_keyframes(previous, current, amount):
    if amount >= 1.:
        return current
    blended = cv2.addWeighted(previous, 1 - amount, current, amount, 0)
    # A newly generated print may still land a little differently even after
    # torso alignment. Give both print footprints a single texture owner.
    old_r, old_g, old_b, _ = cv2.split(previous)
    new_r, new_g, new_b, _ = cv2.split(current)
    old_chroma = cv2.subtract(cv2.max(cv2.max(old_r, old_g), old_b), cv2.min(cv2.min(old_r, old_g), old_b))
    new_chroma = cv2.subtract(cv2.max(cv2.max(new_r, new_g), new_b), cv2.min(cv2.min(new_r, new_g), new_b))
    scale = 255. if previous.dtype == np.uint8 else 1.
    print_changed = (cv2.max(old_chroma, new_chroma) > .23 * scale) & (cv2.absdiff(old_chroma, new_chroma) > .10 * scale)
    if print_changed.any():
        neighborhood = cv2.dilate(print_changed.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        owner = current if amount >= .5 else previous
        blended[neighborhood] = owner[neighborhood]
    return blended


def keyframe_thread_qos(level=0x11):
    if sys.platform == "darwin":
        import ctypes

        setter = ctypes.CDLL(None).pthread_set_qos_class_self_np
        setter.argtypes = (ctypes.c_uint, ctypes.c_int)
        setter.restype = ctypes.c_int
        setter(level, 0)


def small_gray(rgb):
    return cv2.cvtColor(cv2.resize(rgb, FLOW_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)


@lru_cache(maxsize=8)
def map_coordinates(width, height):
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return xx, yy


@lru_cache(maxsize=2)
def coordinate_vectors(width, height):
    return cv2.merge(map_coordinates(width, height))


def parse_thumbnail(pixels):
    return cv2.cvtColor(cv2.resize(pixels, PARSE_FLOW_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)


def base_protection(parse, width, height, outside, kernel_size=5):
    identity = cv2.resize(np.maximum(parse[1], parse[3]), (width, height), interpolation=cv2.INTER_LINEAR)
    core = cv2.dilate((identity >= .50).astype(np.float32), np.ones((kernel_size, kernel_size), dtype=np.uint8))
    np.maximum(identity, core, out=identity)
    if outside is not None:
        np.maximum(identity, cv2.resize(outside, (width, height), interpolation=cv2.INTER_LINEAR), out=identity)
    return identity


@dataclass(slots=True)
class ParseSnapshot:
    shape: tuple[int, int]
    captured: float
    reference: np.ndarray
    maps: np.ndarray
    masks: np.ndarray | None = None
    static_protection: np.ndarray | None = None
    fallback_pose: np.ndarray | None = None


def resize_mask(mask, width, height, bounds=None):
    if bounds is None:
        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    left, top, right, bottom = bounds
    xx, yy = map_coordinates(right - left, bottom - top)
    mx = (xx + (left + .5)) * (mask.shape[1] / width) - .5
    my = (yy + (top + .5)) * (mask.shape[0] / height) - .5
    return cv2.remap(mask, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class NativeParseSession:
    """Keep one in-flight CPU segmentation and align its last complete result."""

    def __init__(self, parser, *, fast_tracking=False, parse_executor=None):
        self.parser = parser
        self.fast_tracking = fast_tracking
        self.parse_executor = parse_executor
        self.latest, self.task = None, None
        self.last_submit = self.last_result = -float("inf")
        self.input_shape = None
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def snapshot(self, pixels):
        now = perf_counter()
        if self.input_shape != pixels.shape[:2]:
            self.latest = None
            self.input_shape = pixels.shape[:2]
        if self.task is not None and self.task.done():
            completed = self.task.result()
            if completed.shape == self.input_shape:
                self.latest, self.last_result = completed, now
            self.task = None
        if self.task is None and now - self.last_submit >= 1. / 15:
            self.last_submit = now
            self.task = asyncio.get_running_loop().run_in_executor(self.parse_executor, self._parse, pixels, now)
        if self.latest is None or now - self.last_result > 3.5 or now - self.latest.captured > 6.0:
            return None
        return self.latest

    async def bootstrap(self, pixels, cached=None):
        """Make the first accepted frame eligible for a keyframe immediately."""
        now = perf_counter()
        self.input_shape = pixels.shape[:2]
        if cached is None or cached.shape != self.input_shape:
            cached = await asyncio.to_thread(self._parse, pixels, now)
        self.latest = cached
        self.last_result = perf_counter()
        self.last_submit = cached.captured
        return self.snapshot(pixels)

    def submit(self, pixels):
        snapshot = self.snapshot(pixels)
        return self.aligned_maps(snapshot, pixels) if snapshot is not None else None

    def displacement(self, snapshot, pixels, *, flow=None, reuse_threshold=1.5):
        thumb = parse_thumbnail(pixels)
        if cv2.mean(cv2.absdiff(thumb, snapshot.reference))[0] <= reuse_threshold:
            return None
        return (self.flow if flow is None else flow).calc(thumb, snapshot.reference, None)

    @staticmethod
    def align_channels(channels, displacement):
        height, width = channels.shape[:2]
        moved = cv2.resize(displacement, (width, height), interpolation=cv2.INTER_LINEAR)
        xx, yy = map_coordinates(width, height)
        return cv2.remap(channels, xx + moved[..., 0] * (width / PARSE_FLOW_SIZE[0]),
                         yy + moved[..., 1] * (height / PARSE_FLOW_SIZE[1]), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def aligned_maps(self, snapshot, pixels, *, flow=None):
        displacement = self.displacement(snapshot, pixels, flow=flow)
        if displacement is None:
            return snapshot.maps
        return self.align_channels(snapshot.maps.transpose(1, 2, 0), displacement).transpose(2, 0, 1)

    def tracking_masks(self, snapshot, pixels, bounds=None, *, flow=None, reuse_threshold=1.5, frame_size=None):
        width, height = frame_size or pixels.shape[:2][::-1]
        displacement = self.displacement(snapshot, pixels, flow=flow, reuse_threshold=reuse_threshold)
        if displacement is None:
            protection = snapshot.static_protection
            if protection.shape != (height, width):
                protection = resize_mask(protection,width,height,bounds)
                protection[protection >= .95] = 1.
            elif bounds is not None:
                left, top, right, bottom = bounds
                protection = protection[top:bottom, left:right]
            return protection, snapshot.maps[2]
        masks = self.align_channels(snapshot.masks, displacement)
        protection = resize_mask(masks[..., 0], width, height, bounds)
        # Keep the opaque part of the warped identity mask opaque.
        protection[protection >= .95] = 1.
        return protection, masks[..., 1]

    def _parse(self, rgb, captured):
        maps = self.parser(rgb)
        snapshot = ParseSnapshot(rgb.shape[:2], captured, parse_thumbnail(rgb), maps)
        if self.fast_tracking:
            height, width = rgb.shape[:2]
            ph, pw = maps.shape[-2:]
            outside = outside_person(maps)
            kernel = max(3, 2 * round(pw / width) + 1)
            coarse = base_protection(maps, pw, ph, outside, kernel_size=kernel)
            snapshot.static_protection = (coarse if width*height >= 450000 else
                                          base_protection(maps, width, height, outside))
            snapshot.masks = cv2.merge((coarse, maps[2]))
            snapshot.fallback_pose = semantic_pose(maps)
        return snapshot

    def close(self):
        if self.task is not None:
            self.task.add_done_callback(_drain)


class RemoteWorkerBusy(RuntimeError):
    """Raised when the remote GPU worker is busy generating an in-flight keyframe (HTTP 429/503)."""


def encode_agnostic_keyframe(rgb, erased, exclusion):
    ok, image = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92,
                             cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    mask_ok, mask = cv2.imencode(".png", erased.astype(np.uint8) | (exclusion.astype(np.uint8) << 1))
    if not ok or not mask_ok:
        raise ValueError("Could not encode V5.3 keyframe")
    return struct.pack("!I", image.nbytes) + image.tobytes() + mask.tobytes()


def decode_agnostic_keyframe(packet, shape):
    if len(packet) < 5:
        raise ValueError("Incomplete V5.3 response")
    length = struct.unpack_from("!I", packet)[0]
    if not 0 < length < len(packet) - 4:
        raise ValueError("Malformed V5.3 response length")
    image = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8, offset=4, count=length), cv2.IMREAD_COLOR)
    bits = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8, offset=4 + length), cv2.IMREAD_GRAYSCALE)
    if image is None or bits is None or image.shape != shape or bits.shape != shape[:2] or (bits > 3).any():
        raise ValueError("Invalid V5.3 image or erase-mask shape")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (bits & 1) != 0, (bits & 2) != 0


def has_visible_torso(points, width, height):
    if points is None or points[11:13, 3].min() < .35:
        return False
    shoulders = points[11:13, :2] * (width, height)
    span = np.linalg.norm(shoulders[0] - shoulders[1])
    return bool(span > 1 and height - shoulders[:, 1].mean() >= .45 * span)


class KeyframeRenderer:
    def __init__(self, base_weights, lora, source, garment, remote_url=None, shape=None, device="mps",
                 coreml_cache=Path(".cache/fashn-coreml"), *, anchor_near_top=False, remote_timeout=None,
                 native_webcam=False, agnostic_mode=None, steps=None, warm_on_start=False,
                 hybrid_official=False, mlx_cache_limit_mib=None, mlx_rope_scale=1., mlx_options=None,
                 experience_v70=False):
        self.base_weights, self.lora = Path(base_weights), Path(lora)
        self.source, self.garment = source, Path(garment)
        self.device, self.shape = device, shape
        self.native_webcam = native_webcam
        self.agnostic_mode = agnostic_mode
        self.steps = steps
        self.warm_on_start = warm_on_start
        self.hybrid_official = hybrid_official
        self.experience_v70 = experience_v70
        self.sleeve_profiles = {}
        self.mlx_cache_limit_mib = mlx_cache_limit_mib
        self.mlx_rope_scale = mlx_rope_scale
        self.mlx_options = mlx_options or {}
        self.garment_category = None
        self.prewarm_garments = ()
        if hybrid_official and (device != "mlx" or remote_url):
            raise ValueError("Hybrid Official rendering uses the local MLX runtime")
        if device == "mlx" and (shape not in ((576, 384), (864, 576)) or native_webcam or agnostic_mode):
            raise ValueError("MLX LiveMirror supports the fast and portrait canvases")
        if mlx_rope_scale != 1. and (device != "mlx" or shape != (576, 384) or mlx_rope_scale != 1.5 or remote_url):
            raise ValueError("MLX RoPE 1.5 requires the local 576×384 fast canvas")
        if agnostic_mode not in (None, "v53") or (agnostic_mode and (native_webcam or anchor_near_top)):
            raise ValueError("V5.3 agnostic generation needs centered conditioning")
        if native_webcam and (anchor_near_top or shape is not None or device == "coreml"):
            raise ValueError("V5.0 webcam inference requires its native canvas and PyTorch backend")
        self.remote_url = remote_url
        self.coreml_cache = Path(coreml_cache)
        self.anchor_near_top = anchor_near_top
        self.remote_retry_at = 0.
        self.remote_jpeg = True
        self.last_backend = None
        self.expected_lora_sha256 = None
        self.remote_garments = set()
        self.default_garment_image = None
        self.default_garment_id = None
        self.garment_conditioning = deque(maxlen=20)
        if remote_url:
            url = urlparse(remote_url)
            local = url.hostname in ("127.0.0.1", "localhost", "::1")
            if url.username or url.password or (url.scheme != "https" and not (url.scheme == "http" and local)):
                raise ValueError("Keyframe worker URL must use HTTPS or local HTTP")
            self.remote_timeout = remote_timeout if remote_timeout is not None else (90 if local else 30)
        self.net = None
        self.model_lease = None
        self.loaded_lora_sha256 = None
        self.semantic_parser = None
        self.lock = threading.Lock()
        self.executor = None

    def start(self):
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, initializer=keyframe_thread_qos,
                                               thread_name_prefix="fashn-keyframe")

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
            self.executor = None

    def ready(self):
        return bool(self.remote_url or (self.lora.is_file() and (self.base_weights / "model.safetensors").is_file()))

    def warm_local(self):
        if self.experience_v70:
            keyframe_thread_qos(0x19)  # QOS_CLASS_USER_INITIATED for startup only.
        try:
            self.prepare()
            if self.device == "mlx":
                for garment in self.prewarm_garments:
                    self.activate_garment(garment)
                self.activate_garment(None)
                self.net.warm(self.steps or int(self.settings["steps"]))
        finally:
            if self.experience_v70:
                keyframe_thread_qos()

    def sample(self, rgb, seed, *, top_anchored=False, align_pose=False, garment=None, cancelled=None):
        if cancelled is not None and cancelled():
            raise CancelledError("The originating keyframe request ended")
        if self.remote_url and perf_counter() >= self.remote_retry_at:
            try:
                result = self.sample_remote(rgb, seed, top_anchored, align_pose, garment=garment)
                self.last_backend = "colab"
                return result
            except HTTPError as error:
                code = error.code
                error.close()
                if code in (429, 503):
                    raise RemoteWorkerBusy(f"Remote FASHN worker busy (HTTP {code})") from None
                self.remote_retry_at = perf_counter() + 10
                log.warning("Remote FASHN worker HTTP %s; using local M5", code)
            except (OSError, ValueError, cv2.error) as error:
                self.remote_retry_at = perf_counter() + 10
                log.warning("Remote FASHN worker unavailable (%s); using local M5", type(error).__name__)

        if cancelled is not None and cancelled():
            raise CancelledError("The originating keyframe request ended")
        self.activate_garment(garment)
        steps = self.steps or int(self.settings["steps"])
        if self.agnostic_mode == "v53":
            self.last_backend = self.device
            return self.net.generate_agnostic(rgb, seed, steps, cancelled=cancelled)
        result, _ = self.net.generate([rgb], [seed], steps, guidance=1.,
                                      top_anchored=[top_anchored], align_pose=[align_pose], cancelled=cancelled)
        self.last_backend = self.device
        return np.asarray(result[0])

    def activate_garment(self, garment):
        self.prepare()
        if garment is not None:
            identifier, path = garment
            if identifier != self.net.garment_sha256:
                started = perf_counter()
                with Image.open(path) as cloth:
                    hit = self.net.set_garment(cloth)
                if self.net.garment_sha256 != identifier:
                    self.net.set_garment(self.default_garment_image)
                    raise ValueError("Garment file changed during keyframe generation")
                self.garment_conditioning.append({"garment_id": identifier, "cache_hit": hit,
                                                  "cache_source": getattr(self.net, "garment_cache_source", None),
                                                  "conditioning_ms": (perf_counter() - started)*1000})
        elif self.net.garment_sha256 != self.default_garment_id:
            self.net.set_garment(self.default_garment_image)

    def sample_remote(self, rgb, seed, top_anchored, align_pose, *, garment=None):
        from training.archive import sha256

        token = os.environ.get("VTON_REMOTE_GPU_TOKEN")
        headers = {"X-VTON-Seed": str(seed),
                   "X-VTON-Top-Anchor": "1" if top_anchored else "0",
                   "X-VTON-Align-Pose": "1" if align_pose else "0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        garment_id = None
        if garment is not None:
            garment_id, path = garment
            headers["X-VTON-Garment-ID"] = garment_id
            if garment_id not in self.remote_garments:
                upload = Request(self.remote_url.rsplit("/", 1)[0] + "/garments", data=Path(path).read_bytes(),
                                 headers={"Authorization": headers.get("Authorization", ""), "Content-Type": "image/png",
                                          "X-VTON-Garment-ID": garment_id})
                with urlopen(upload, timeout=self.remote_timeout) as response:
                    if response.headers.get("X-VTON-Garment-ID") != garment_id:
                        raise ValueError("Remote worker did not register the selected garment")
                self.remote_garments.add(garment_id)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        while True:
            if self.remote_jpeg:
                headers["Content-Type"] = "image/jpeg"
                ok, image = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92,
                                         cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
            else:
                headers["Content-Type"] = "image/png"
                ok, image = cv2.imencode(".png", bgr)
            if not ok:
                raise ValueError("Could not encode keyframe")
            request = Request(self.remote_url, data=image.tobytes(), headers=headers)
            try:
                with urlopen(request, timeout=self.remote_timeout) as response:
                    packet = response.read((8 << 20) + 1)
                    digest = response.headers.get("X-VTON-LoRA-SHA256")
                    media = response.headers.get_content_type()
                    if garment_id is not None and response.headers.get("X-VTON-Garment-ID") != garment_id:
                        raise ValueError("Remote worker rendered a different garment")
                break
            except HTTPError as error:
                if error.code == 404 and garment_id is not None:
                    self.remote_garments.discard(garment_id)
                if error.code != 415 or not self.remote_jpeg:
                    raise
                error.close()
                self.remote_jpeg = False
        if self.expected_lora_sha256 is None:
            self.expected_lora_sha256 = sha256(self.lora)
        if digest != self.expected_lora_sha256:
            raise ValueError("Remote worker returned a different LoRA checkpoint")
        if len(packet) > 8 << 20:
            raise ValueError("Remote worker keyframe exceeds size limit")
        if self.agnostic_mode == "v53":
            if media != AGNOSTIC_MEDIA:
                raise ValueError("Remote worker omitted its V5.3 agnostic mask")
            self.loaded_lora_sha256 = digest
            return decode_agnostic_keyframe(packet, rgb.shape)
        image = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != rgb.shape:
            raise ValueError("Remote worker returned an invalid RGB shape")
        self.loaded_lora_sha256 = digest
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def prepare(self):
        if self.net is not None:
            return
        if sys.platform == "darwin" and self.model_lease is None:
            # The renderer that allocates the local weights owns this lease.
            # Threaded servers, isolated workers and parity tests share it.
            import fcntl

            cache = Path(__file__).resolve().parents[1] / ".cache"
            cache.mkdir(exist_ok=True)
            lease = (cache / "live-fashn.lock").open("a")
            try:
                fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                lease.close()
                raise RuntimeError("Another local renderer already owns the FASHN model") from error
            self.model_lease = lease
        from training.archive import sha256
        from training.fashn_v15 import BASE_SHA256, GARMENT_SHAPE, NATIVE, WEBCAM_NATIVE, FashnV15

        weights = self.base_weights / "model.safetensors"
        if sha256(weights) != BASE_SHA256:
            raise ValueError("The local FASHN weights have the wrong SHA-256")
        with Image.open(self.garment) as base:
            if self.native_webcam or self.agnostic_mode == "v53" or self.hybrid_official:
                cloth = base.convert("RGBA")
            else:
                cloth = Image.new("RGB", base.size, "white")
                cloth.paste(base, mask=base.getchannel("A"))
        if self.device == "mlx":
            from engine.fashn_mlx import MlxFashn

            net = MlxFashn(self.base_weights, cloth, self.source, lora=self.lora, cooperative=True, shape=self.shape,
                           hybrid_official=self.hybrid_official, cache_limit_mib=self.mlx_cache_limit_mib,
                           rope_scale=self.mlx_rope_scale, **self.mlx_options)
            self.settings, self.loaded_lora_sha256 = net.settings, sha256(self.lora)
        elif self.device == "coreml":
            from engine.fashn_coreml import FashnCoreML
            net = FashnCoreML(self.base_weights, self.lora, cloth, self.shape or NATIVE,
                              self.source, self.coreml_cache, agnostic_mode=self.agnostic_mode)
            self.settings, self.loaded_lora_sha256 = net.settings, net.lora_sha256
        else:
            from training.distill_fashn_lora import load_lora
            options = {}
            shape = self.shape or NATIVE
            if self.agnostic_mode == "v53":
                from safetensors import safe_open

                with safe_open(self.lora, framework="pt") as file:
                    metadata = file.metadata() or {}
                padding = metadata.get("pad_mode")
                if ((metadata.get("agnostic_mode"), metadata.get("steps")) != ("v53", "3")
                        or padding not in ("zero", "white_replicate")):
                    raise ValueError("Adapter does not match V5.3 agnostic three-step conditioning")
                options = dict(agnostic_mode="v53", pad_mode=padding, rope_scale=1.5 if shape == (576, 384) else 1.)
            if self.native_webcam:
                from safetensors import safe_open

                with safe_open(self.lora, framework="pt") as file:
                    metadata = file.metadata() or {}
                if (metadata.get("native_shape") != "432,768" or metadata.get("garment_shape") != "576,384"
                        or metadata.get("steps") != "3" or metadata.get("garment_dilation") not in ("3", "5")):
                    raise ValueError("Adapter is not compatible with the native-pruned V5.0 runtime")
                shape = WEBCAM_NATIVE
                options = dict(garment_shape=GARMENT_SHAPE, prune_garment_bg=True,
                               garment_dilation=int(metadata["garment_dilation"]))
            net = FashnV15(self.base_weights, cloth, self.device, shape, source=self.source, cooperative=True, **options)
            self.settings = load_lora(net.core, self.lora, merge=True)
            self.loaded_lora_sha256 = sha256(self.lora)
        self.net = net
        self.default_garment_image = cloth
        self.default_garment_id = net.garment_sha256

    def make(self, rgb, parse, points, seed, sequence, *, garment=None, cancelled=None):
        with self.lock:
            start = perf_counter()
            h, w = rgb.shape[:2]
            if self.hybrid_official:
                return self.make_hybrid(rgb, parse, points, seed, sequence, start, garment, cancelled)
            if self.agnostic_mode == "v53":
                return self.make_agnostic(rgb, parse, points, seed, sequence, start, garment=garment, cancelled=cancelled)
            if self.native_webcam and w >= h:
                x0, y0, x1, y1 = 0, 0, w, h
            elif garment is not None:
                x0, y0, x1, y1 = half_body_roi(parse, points, w, h, preserve_hem=True)
            else:
                x0, y0, x1, y1 = visible_roi(parse, points, w, h)
            original = rgb[y0:y1, x0:x1]
            top_anchored = self.anchor_near_top and y0 <= .04 * h
            # A shoulder-only fallback has no arm context to preserve. The
            # trusted-arm case can align its centered pose with the RGB crop.
            align_pose = False
            if top_anchored and points is not None:
                arms = points[13:17]
                inside_roi = ((arms[:, :2] >= 0) & (arms[:, :2] <= 1)).all(axis=1)
                align_pose = bool(((arms[:, 3] >= .40) & inside_roi).any())
            sample_start = perf_counter()
            changed = self.sample(original, seed, top_anchored=top_anchored, align_pose=align_pose,
                                  garment=garment, cancelled=cancelled)
            sample_ms = (perf_counter() - sample_start) * 1000
            if self.semantic_parser is None:
                from training.real_sources_v31 import SemanticParser
                self.semantic_parser = SemanticParser()
            full = rgb.copy()
            full[y0:y1, x0:x1] = changed
            parsed = self.semantic_parser(full)
            alpha = edit_matte(rgb, full, parse, parsed)
            alpha[:y0], alpha[y1:], alpha[:, :x0], alpha[:, x1:] = 0, 0, 0, 0
            color = extend_garment_edge(full, alpha, parsed)
            shaded = color.astype(np.float32) * (alpha[..., None] / 255)
            return Keyframe(small_gray(rgb), shaded, alpha, sequence,
                            (perf_counter() - start) * 1000, perf_counter(), pose_aligned=align_pose,
                            points_k=points.copy() if points is not None else None, sample_ms=sample_ms)

    def make_hybrid(self, rgb, parse, points, seed, sequence, start, garment, cancelled):
        from training.agnostic_v53 import agnostic_edit_matte
        from training.fashn_v15 import check_keyframe_cancelled

        check_keyframe_cancelled(cancelled)
        self.activate_garment(garment)
        category = self.garment_category(garment[0]) if garment is not None and self.garment_category else "tshirt"
        options = {}
        if self.experience_v70:
            from training.experience_v70 import sleeve_type
            identifier = self.net.garment_sha256
            if identifier not in self.sleeve_profiles:
                cloth = self.default_garment_image if garment is None else None
                if cloth is None:
                    with Image.open(garment[1]) as upload:
                        profile = sleeve_type(upload, category)
                else:
                    profile = sleeve_type(cloth, category)
                if len(self.sleeve_profiles) >= 64:
                    self.sleeve_profiles.pop(next(iter(self.sleeve_profiles)))
                self.sleeve_profiles[identifier] = profile
            options["target_sleeve"] = self.sleeve_profiles[identifier]
        case = self.net.hybrid.prepare(rgb, points, category, parse=parse, preserve_hem=True, **options)
        steps = self.steps or int(self.settings["steps"])
        began = perf_counter()
        edited = self.net.generate_hybrid(case, seed, steps, cancelled=cancelled)
        sample_ms = (perf_counter()-began)*1000
        self.last_backend = self.device
        left, top, right, bottom = case["roi"]
        region = np.s_[top:bottom, left:right]
        old_crop = case["old_maps"][region].transpose(2, 0, 1)
        new_parse = self.semantic_parser(edited)
        new_maps = sized_maps(new_parse, (right-left, bottom-top))
        if self.experience_v70:
            from training.experience_v70 import garment_finish, neckline_alpha_support
        target_cloth = new_maps[..., 4] >= .35
        edit_mask = case["mask"] | (cv2.dilate(target_cloth.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0)
        protection = None
        exclusion = case["exclusion"]
        if self.experience_v70:
            protection = keyframe_protection_v70(parse, case["identity"], new_maps, rgb.shape[:2], region)
            if case["virtual_extension"]:
                collar = neckline_alpha_support(rgb[region], case["old_maps"][region], new_maps,
                                                case["roi_landmarks"], exclusion, case["identity"])
                exclusion = exclusion & ~collar
                edit_mask |= collar
                protection[collar] = 1.
            edit_mask &= protection > .01
        matte = agnostic_edit_matte(rgb[region], edited, old_crop, new_parse, edit_mask,
                                   exclusion, return_rgb=not self.experience_v70)
        if self.experience_v70:
            patch = matte
            color = garment_finish(rgb[region], edited, patch, case["old_maps"][region], new_maps,
                                   exclusion, bottom_visible=case["virtual_extension"] > 0)
            patch *= protection
        else:
            patch, color = matte
        alpha = np.zeros(rgb.shape[:2], np.float32)
        rgba = np.zeros(rgb.shape, np.float32)
        alpha[region] = patch
        rgba[region] = color * (patch[..., None]/255.)
        key = Keyframe(small_gray(rgb), rgba, alpha, sequence, (perf_counter()-start)*1000, perf_counter(),
                       points_k=points.copy(), pose_aligned=True, sample_ms=sample_ms,
                       face_alpha=float(patch[case["identity"]].max(initial=0)))
        if self.experience_v70:
            from engine.articulated_v70 import SleeveGrid
            key.articulation = SleeveGrid.from_keyframe(key.support, points, (rgb.shape[1], rgb.shape[0]),
                                                        new_maps[...,4], options["target_sleeve"],
                                                        cloth_origin=(left, top))
        return key

    def make_agnostic(self, rgb, parse, points, seed, sequence, start, *, garment=None, cancelled=None):
        from training.agnostic_v53 import agnostic_edit_matte, visible_roi_v53
        from training.real_sources_v31 import SemanticParser

        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = visible_roi_v53(parse, points, width, height)
        region = np.s_[y0:y1, x0:x1]
        original = rgb[region]
        sample_start = perf_counter()
        changed, erased, excluded = self.sample(original, seed, garment=garment, cancelled=cancelled)
        sample_ms = (perf_counter() - sample_start) * 1000
        if self.semantic_parser is None:
            self.semantic_parser = SemanticParser()
        new_parse = self.semantic_parser(changed)
        old_parse = sized_maps(parse, (width, height))[region].transpose(2, 0, 1)
        alpha_roi, matched = agnostic_edit_matte(original, changed, old_parse, new_parse, erased, excluded, return_rgb=True)
        alpha = np.zeros((height, width), dtype=np.float32)
        premultiplied = np.zeros(rgb.shape, dtype=np.float32)
        alpha[region] = alpha_roi
        premultiplied[region] = matched * (alpha_roi[..., None] / 255.)
        return Keyframe(small_gray(rgb), premultiplied, alpha, sequence, (perf_counter() - start) * 1000,
                        perf_counter(), points_k=points.copy() if points is not None else None, sample_ms=sample_ms)


class LiveMirror:
    def __init__(self, renderer, seed, *, garment=None, fast_tracking=False, pipelined=False, tracking_alpha16=False):
        self.renderer = renderer
        self.fast_tracking = fast_tracking
        self.pipelined = pipelined
        self.experience_v70 = getattr(renderer, "experience_v70", False)
        self.fade_length = 10 if self.experience_v70 else FADE_FRAMES
        self.tracking_alpha16 = tracking_alpha16
        self.tracker = threading.local()
        self.seed = seed
        self.garment = garment
        self.cancel_keyframe = threading.Event()
        self.previous = self.current = None
        self.task = None
        self.fade_frames = self.fade_length
        self.min_interval = .12
        self.last_request = -float("inf")
        self.last_error = None
        self.points = None
        self.last_tracking_stages = None

    def prime(self, rgb, rgba, sequence, points=None):
        pixels = np.frombuffer(rgba, dtype=np.uint8).reshape(*rgb.shape[:2], 4)
        alpha = pixels[..., 3].astype(np.float32) / 255
        premultiplied = (pixels[..., :3].astype(np.float32) / 255) * alpha[..., None]
        self.current = Keyframe(small_gray(rgb), premultiplied, alpha, sequence, 0., perf_counter(), generated=False,
                                points_k=points.copy() if points is not None else None)
        if self.pipelined:
            self.current.compact_for_tracking(rgb, alpha16=self.tracking_alpha16, crop=self.experience_v70)

    def update_pose(self, points, size):
        if points is None:
            self.points = None
            return
        current = points.copy()
        if self.points is not None:
            indices = slice(11, 25)
            old, new = self.points[indices], current[indices]
            visible = (old[:, 3] >= .35) & (new[:, 3] >= .35)
            span = max(1., np.linalg.norm((current[11, :2] - current[12, :2]) * size))
            distance = np.linalg.norm((new[:, :2] - old[:, :2]) * size, axis=1) / span
            weight = np.clip(.40 + distance * 4., .40, .92)
            new[visible, :2] = old[visible, :2] + weight[visible, None] * (new[visible, :2] - old[visible, :2])
        self.points = current

    def submit(self, rgb, parse, points, sequence, *, gray=None, native=None, frame_size=None, allow_keyframe=True):
        start = perf_counter()
        w, h = frame_size or rgb.shape[:2][::-1]
        self.update_pose(points, (w, h))
        if self.current is not None and self.current.frame_shape != (h, w):
            self.previous = self.current = None
        if self.task is not None and self.task.done():
            try:
                newest = self.task.result()
                if newest.frame_shape == (h, w):
                    newest.queued_at = self.last_request
                    self.previous, self.current = self.current, newest
                    self.fade_frames = 0
                self.last_error = None
            except RemoteWorkerBusy:
                self.last_request = start + .13
            except Exception as error:
                if self.last_error != str(error):
                    log.warning("Could not generate a FASHN keyframe (%s)", type(error).__name__)
                self.last_error = str(error)
            finally:
                self.task = None
        if (not allow_keyframe or points is None or not self.renderer.ready()
                or self.task is not None or start - self.last_request < self.min_interval):
            return
        if self.garment is not None or self.experience_v70:
            framing = body_context(points, w, h)
            if not (framing["half_body_supported"] or (self.experience_v70 and framing["chest_up_supported"])):
                return
        if getattr(self.renderer, "agnostic_mode", None) == "v53" and not has_visible_torso(points, w, h):
            return
        if self.last_error and start - self.last_request < 2:
            return
        if self.current is not None and self.current.generated:
            frame_gray = small_gray(rgb) if gray is None else gray
            delta = cv2.mean(cv2.absdiff(frame_gray, self.current.gray))[0]
            if delta <= 3.5 and not limbs_moved(self.current.points_k, points, (w, h)):
                return
        self.last_request = start
        self.renderer.start()
        frame, captured_pose = rgb.copy(), self.points.copy()
        def capture():
            maps = parse
            if native is not None:
                parser, snapshot = native
                flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
                maps = parser.aligned_maps(snapshot, frame, flow=flow)
            key = self.renderer.make(frame, maps, captured_pose, self.seed, sequence,
                                     garment=self.garment, cancelled=self.cancel_keyframe.is_set)
            if self.pipelined or self.experience_v70:
                key.compact_for_tracking(frame, alpha16=self.tracking_alpha16, crop=self.experience_v70)
            return key
        self.task = asyncio.get_running_loop().run_in_executor(self.renderer.executor, capture)

    def flow_worker(self, name):
        flow = getattr(self.tracker, name, None)
        if flow is None:
            flow = create_dis()
            setattr(self.tracker, name, flow)
        return flow

    def residual_flow(self, curr, aligned, motion, limit, *, one_way=False):
        strength = max(0., 1. - motion / .12)
        if strength == 0. or cv2.mean(cv2.absdiff(curr, aligned))[0] <= 1.0:
            return None
        width, height = FLOW_SIZE
        qx, qy = map_coordinates(width, height)
        backward = self.flow_worker("backward").calc(curr, aligned, None)
        sx, sy = qx + backward[..., 0], qy + backward[..., 1]
        consistent = (sx >= 0) & (sy >= 0) & (sx < width - 1) & (sy < height - 1)
        if not one_way:
            forward = self.flow_worker("reverse").calc(aligned, curr, None)
            inverse = cv2.remap(forward, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            error = backward + inverse
            consistent &= cv2.magnitude(error[..., 0], error[..., 1]) <= 1.
        magnitude = cv2.magnitude(backward[..., 0], backward[..., 1])
        factor = strength * consistent * np.minimum(1., limit / np.maximum(magnitude, 1e-6))
        flow = cv2.GaussianBlur(backward * factor[..., None], (5, 5), 1.)
        # Keep the residual map locally invertible so it cannot fold the print.
        gradient = max(np.abs(np.diff(flow, axis=0)).max(), np.abs(np.diff(flow, axis=1)).max())
        return flow * min(1., .42 / max(float(gradient), 1e-6))

    def warp(self, key, curr, width, height, points, *, residual=True, one_way=False):
        transform, motion = torso_transform(key.points_k, points, width, height)
        bones = key.articulation.transforms(key.points_k, points, (width, height), transform) if key.articulation else ()
        thumb_scale = np.array(FLOW_SIZE, np.float32) / np.array((width, height), np.float32)
        flow = None
        if residual and motion < .12:
            thumb_transform = transform.copy()
            thumb_transform[:, :2] *= thumb_scale[:, None] / thumb_scale[None, :]
            offset = (thumb_scale - 1.) * .5
            thumb_transform[:, 2] = transform[:, 2] * thumb_scale + offset - thumb_transform[:, :2] @ offset
            aligned = cv2.warpAffine(key.gray, thumb_transform, FLOW_SIZE, borderMode=cv2.BORDER_REFLECT_101)
            limit = min(2.5, MAX_RESIDUAL_PX * min(thumb_scale))
            flow = self.residual_flow(curr, aligned, motion, limit, one_way=one_way)
        left, top, right, bottom = key.support
        if left == right or top == bottom:
            return np.empty((0, 0, 4), dtype=key.premultiplied_rgba.dtype), (0, 0, 0, 0)
        corners = np.float32([[left, top], [left, bottom], [right, top], [right, bottom]])
        bounds = corners @ transform[:, :2].T + transform[:, 2]
        if bones:
            bounds = np.concatenate([bounds, *key.articulation.transformed_bounds(bones)])
        pad = max(3, round(MAX_RESIDUAL_PX) + 2) if flow is not None else 3
        x0, y0 = np.clip(np.floor(bounds.min(0)).astype(int) - pad, (0, 0), (width, height))
        x1, y1 = np.clip(np.ceil(bounds.max(0)).astype(int) + pad, (0, 0), (width, height))
        x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
        size = (x1 - x0, y1 - y0)
        if not all(size):
            return np.empty((0, 0, 4), dtype=key.premultiplied_rgba.dtype), (0, 0, 0, 0)
        if flow is None and not bones:
            cropped = transform.copy()
            cropped[:, 2] -= (x0, y0)
            layer = key.affine_layer(cropped, size)
            return layer, (x0, y0, x1, y1)

        # Compose the inverse maps and resample RGBA once to retain fine texture.
        inverse = cv2.invertAffineTransform(transform).astype(np.float32)
        roi_inverse = inverse.copy()
        roi_inverse[:, 2] += inverse[:, :2] @ (x0, y0) - np.float32(key.storage_origin)
        vectors = coordinate_vectors(*size)
        if flow is not None:
            xx, yy = map_coordinates(*size)
            if self.fast_tracking:
                # Preserve the full-frame pixel-center scale in this patch.
                moved = cv2.remap(flow, (xx + (x0 + .5)) * thumb_scale[0] - .5,
                                  (yy + (y0 + .5)) * thumb_scale[1] - .5, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            else:
                moved = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
            vectors = cv2.merge((xx + moved[..., 0] / thumb_scale[0], yy + moved[..., 1] / thumb_scale[1]))
        maps = cv2.transform(vectors, roi_inverse)
        if bones:
            grid = key.articulation.inverse_grid((x0, y0, x1, y1), inverse, bones)
            delta = cv2.resize(grid, size, interpolation=cv2.INTER_LINEAR)
            np.add(maps, delta[..., :2], out=maps)
            rgba = key.remap_layer(maps, local=True)
            # Remove the old sleeve footprint where that bone moved away.
            opacity = delta[...,2]
            if rgba.dtype == np.uint8:
                mask = cv2.convertScaleAbs(opacity, alpha=255.)
                rgba = cv2.multiply(rgba, cv2.merge((mask,)*4), scale=1./255.)
            else:
                rgba *= opacity[...,None]
        else:
            rgba = key.remap_layer(maps, local=True)
        return rgba, (x0, y0, x1, y1)

    def prepare_render(self, shape, points):
        key = self.current
        if key is None or key.frame_shape != shape:
            return None
        previous, blend, opacity = self.previous, 1., 1.
        if self.fade_frames < self.fade_length:
            self.fade_frames += 1
            amount = self.fade_frames / self.fade_length
            if self.experience_v70:
                amount = .5 - .5 * np.cos(np.pi * amount)
            if previous is None:
                opacity = amount
            else:
                blend = amount
                if self.fade_frames == self.fade_length:
                    self.previous = None
        else:
            previous = None
        pose = self.points if self.points is not None else points
        return TrackingFrame(key, previous, blend, opacity, pose, self.pipelined and self.task is not None)

    def render(self, rgb, parse, points=None, *, gray=None, compact=False, native=None, frame_size=None):
        self.last_tracking_stages = None
        job = self.prepare_render(frame_size[::-1] if frame_size else rgb.shape[:2], points)
        if job is None:
            return None
        patch, elapsed, stages = self.render_frame(job, rgb, parse, points, gray=gray, compact=compact, native=native,
                                                   frame_size=frame_size)
        self.last_tracking_stages = stages
        return patch, elapsed

    def render_frame(self, job, rgb, parse, points, *, gray=None, compact=False, native=None, frame_size=None):
        start = perf_counter()
        w, h = frame_size or rgb.shape[:2][::-1]
        if gray is None:
            gray = small_gray(rgb)
        layer, (x0, y0, x1, y1) = self.warp(job.key, gray, w, h, job.live_pose, one_way=job.refreshing)
        if job.previous is not None:
            old_layer, (left, top, right, bottom) = self.warp(job.previous, gray, w, h, job.live_pose,
                                                               residual=not self.fast_tracking)
            xmin, ymin, xmax, ymax = min(x0, left), min(y0, top), max(x1, right), max(y1, bottom)
            extent = (ymax - ymin, xmax - xmin, 4)
            if extent[0] and extent[1]:
                old_box = np.zeros(extent, dtype=layer.dtype)
                box = np.zeros_like(old_box)
                old_box[top - ymin:bottom - ymin, left - xmin:right - xmin] = old_layer
                box[y0 - ymin:y1 - ymin, x0 - xmin:x1 - xmin] = layer
                layer = blend_keyframes(old_box, box, job.blend)
            x0, y0, x1, y1 = xmin, ymin, xmax, ymax
        if x0 == x1 or y0 == y1:
            empty = (np.empty((0, 0, 4), dtype=np.uint8), 0, 0) if compact else bytes(h * w * 4)
            return empty, (perf_counter() - start) * 1000, None
        warped_at = perf_counter()
        bounds = (x0, y0, x1, y1)
        region = np.s_[y0:y1, x0:x1]
        if native is not None:
            parser, snapshot = native
            flow = self.flow_worker("parse") if self.pipelined else None
            protected, skin = parser.tracking_masks(snapshot, rgb, bounds, flow=flow,
                                                     frame_size=(w, h),
                                                     reuse_threshold=2.5 if self.pipelined else 1.5)
            arms = forearm_keepout(skin, points, w, h, skin_only=True, bounds=bounds)
        else:
            scene = getattr(self.tracker, "scene_protection", None)
            if getattr(self.tracker, "protected_parse", None) is not parse or scene.shape != (h, w):
                scene = base_protection(parse, w, h, outside_person(parse))
                self.tracker.protected_parse, self.tracker.scene_protection = parse, scene
            protected = scene[region]
            arms = forearm_keepout(parse, points, w, h, bounds=bounds if self.fast_tracking else None)
            if arms is not None and not self.fast_tracking:
                arms = arms[region]
        if arms is not None:
            protected = np.maximum(protected, arms)
        protected_at = perf_counter()
        rgb_patch, alpha_mask = encode_tracked_layer(layer, protected, job.opacity, sparse=self.experience_v70 or job.key.articulation is not None)
        if compact:
            rgba = np.empty((y1 - y0, x1 - x0, 4), dtype=np.uint8)
            cv2.mixChannels([rgb_patch, alpha_mask], [rgba], (0, 0, 1, 1, 2, 2, 3, 3))
            finished = perf_counter()
            stages = ((warped_at - start) * 1000, (protected_at - warped_at) * 1000, (finished - protected_at) * 1000)
            return (rgba, x0, y0), (finished - start) * 1000, stages
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        cv2.mixChannels([rgb_patch, alpha_mask], [rgba[region]], (0, 0, 1, 1, 2, 2, 3, 3))
        return rgba.tobytes(), (perf_counter() - start) * 1000, None

    def shutdown(self):
        # Cancel local diffusion at its next block boundary. The single worker
        # remains responsible for a remote request until that request returns.
        self.cancel_keyframe.set()
        if self.task is not None:
            self.task.add_done_callback(_drain)


def keyframe_protection_v70(parse, identity, new_maps, shape, region):
    h, w = shape
    outer = outside_person(parse)
    visible = 1. - cv2.resize(outer, (w,h), interpolation=cv2.INTER_LINEAR)[region] if outer is not None else np.ones_like(identity,dtype=np.float32)
    if identity.any():
        distance = cv2.distanceTransform((~identity).astype(np.uint8), cv2.DIST_L2,5)
        throat = (new_maps[...,2]>=.35) & (new_maps[...,4]<.25) & (distance<5)
        visible[throat] *= .5-.5*np.cos(np.pi*distance[throat]/5)
        visible[identity]=0
    return visible


def encode_tracked_layer(layer, protected, opacity, *, sparse=False):
    image, alpha = layer[..., :3], layer[..., 3]
    if layer.dtype == np.uint8:
        if sparse:
            alpha = cv2.extractChannel(layer, 3)
            colors = cv2.cvtColor(layer, cv2.COLOR_RGBA2RGB)
            rgb = cv2.copyTo(colors, alpha)
            edges = np.flatnonzero(cv2.inRange(alpha, 1, 254))
            if edges.size:
                flat = rgb.reshape(-1, 3)
                edge_alpha = alpha.ravel()[edges]
                flat[edges] = unpremultiply_lut()[edge_alpha[:, None], flat[edges]]
        else:
            rgb = unpremultiply_lut()[alpha[..., None], image]
        mask = cv2.multiply(alpha, 1 - protected, scale=opacity, dtype=cv2.CV_8U)
        return rgb, mask
    denominator = cv2.max(alpha, 1e-5)
    color = cv2.divide(image, cv2.merge((denominator, denominator, denominator)))
    return cv2.convertScaleAbs(color, alpha=255.), cv2.convertScaleAbs(
        cv2.multiply(alpha, 1 - protected), alpha=255. * opacity)


def _drain(task):
    if not task.cancelled():
        task.exception()
