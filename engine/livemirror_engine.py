"""Asynchronous FASHN keyframes and per-frame CPU optical-flow composition."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from functools import lru_cache
import logging
import os
from pathlib import Path
import threading
from time import perf_counter
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image


FLOW_SIZE = (320, 180)
PARSE_FLOW_SIZE = (160, 90)
FADE_FRAMES = 5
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
    premultiplied_rgba: np.ndarray = field(init=False, repr=False)
    support: tuple[int, int, int, int] = field(init=False, repr=False)

    def __post_init__(self):
        self.premultiplied_rgba = np.concatenate((self.premultiplied, self.alpha[..., None]), axis=2)
        self.premultiplied = self.premultiplied_rgba[..., :3]
        self.alpha = self.premultiplied_rgba[..., 3]
        x, y, width, height = cv2.boundingRect(cv2.compare(self.alpha, 0., cv2.CMP_GT))
        self.support = x, y, x + width, y + height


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


def forearm_keepout(parse, points, width, height):
    """Protect visible live forearm skin that crosses a tracked garment patch."""
    if points is None or points[11:13, 3].min() < .35:
        return None
    ph, pw = parse.shape[-2:]
    pixel_points = np.rint(points[:, :2] * (pw, ph)).astype(int)
    span = np.linalg.norm(pixel_points[11] - pixel_points[12])
    corridor = np.zeros((ph, pw), dtype=np.uint8)
    for elbow, wrist in ((13, 15), (14, 16)):
        if min(points[elbow, 3], points[wrist, 3]) >= .40:
            cv2.line(corridor, tuple(pixel_points[elbow]), tuple(pixel_points[wrist]), 1,
                     max(3, round(span * .23)))
    if not corridor.any():
        return None
    skin = np.clip((parse[2] - .57) / .28, 0, 1) * corridor
    return cv2.resize(skin, (width, height), interpolation=cv2.INTER_LINEAR)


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


def small_gray(rgb):
    return cv2.cvtColor(cv2.resize(rgb, FLOW_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)


@lru_cache(maxsize=8)
def map_coordinates(width, height):
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return xx, yy


class NativeParseSession:
    """One in-flight CPU parser job per stream; frame processing uses the latest map."""

    def __init__(self, parser):
        self.parser = parser
        self.latest, self.task = None, None
        self.reference = None
        self.captured = -float("inf")
        self.last_submit = -float("inf")
        self.last_result = -float("inf")
        self.input_shape = None
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def submit(self, pixels):
        now = perf_counter()
        shape_changed = self.input_shape != pixels.shape[:2]
        if shape_changed:
            self.latest = None
            self.reference = None
            self.input_shape = pixels.shape[:2]
        if self.task is not None and self.task.done():
            shape, captured, reference, maps = self.task.result()
            if shape == self.input_shape:
                self.latest, self.reference = maps, reference
                self.captured, self.last_result = captured, now
            self.task = None
        thumb = cv2.cvtColor(cv2.resize(pixels, PARSE_FLOW_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        if self.task is None and now - self.last_submit >= 1. / 15:
            self.last_submit = now
            self.task = asyncio.create_task(asyncio.to_thread(self._parse, pixels, thumb, now))
        if self.latest is None or now - self.last_result > .9 or now - self.captured > 1.8:
            return None
        if cv2.absdiff(thumb, self.reference).mean() <= 1.5:
            return self.latest
        h, w = self.latest.shape[-2:]
        displacement = self.flow.calc(thumb, self.reference, None)
        moved = cv2.resize(displacement, (w, h), interpolation=cv2.INTER_LINEAR)
        xx, yy = map_coordinates(w, h)
        aligned = cv2.remap(self.latest.transpose(1, 2, 0),
                            xx + moved[..., 0] * w / PARSE_FLOW_SIZE[0],
                            yy + moved[..., 1] * h / PARSE_FLOW_SIZE[1],
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return aligned.transpose(2, 0, 1)

    def _parse(self, rgb, reference, captured):
        return rgb.shape[:2], captured, reference, self.parser(rgb)

    def close(self):
        if self.task is not None:
            self.task.add_done_callback(_drain)


class KeyframeRenderer:
    def __init__(self, base_weights, lora, source, garment, remote_url=None, shape=None, device="mps",
                 coreml_cache=Path(".cache/fashn-coreml"), *, anchor_near_top=False, remote_timeout=None):
        self.base_weights, self.lora = Path(base_weights), Path(lora)
        self.source, self.garment = source, Path(garment)
        self.device, self.shape = device, shape
        self.remote_url = remote_url
        self.coreml_cache = Path(coreml_cache)
        self.anchor_near_top = anchor_near_top
        self.remote_retry_at = 0.
        self.last_backend = None
        self.expected_lora_sha256 = None
        if remote_url:
            url = urlparse(remote_url)
            local = url.hostname in ("127.0.0.1", "localhost", "::1")
            if url.username or url.password or (url.scheme != "https" and not (url.scheme == "http" and local)):
                raise ValueError("Keyframe worker URL must use HTTPS or local HTTP")
            self.remote_timeout = remote_timeout if remote_timeout is not None else (90 if local else 30)
        self.net = None
        self.loaded_lora_sha256 = None
        self.semantic_parser = None
        self.lock = threading.Lock()

    def ready(self):
        return bool(self.remote_url or (self.lora.is_file() and (self.base_weights / "model.safetensors").is_file()))

    def sample(self, rgb, seed, *, top_anchored=False, align_pose=False):
        if self.remote_url and perf_counter() >= self.remote_retry_at:
            try:
                result = self.sample_remote(rgb, seed, top_anchored, align_pose)
                self.last_backend = "colab"
                return result
            except (OSError, ValueError, cv2.error) as error:
                self.remote_retry_at = perf_counter() + 10
                log.warning("Remote FASHN worker unavailable (%s); using local M5", type(error).__name__)

        self.prepare()
        result, _ = self.net.generate([rgb], [seed], int(self.settings["steps"]), guidance=1.,
                                      top_anchored=[top_anchored], align_pose=[align_pose])
        self.last_backend = self.device
        return np.asarray(result[0])

    def sample_remote(self, rgb, seed, top_anchored, align_pose):
        from training.archive import sha256

        ok, image = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("Could not encode keyframe")
        token = os.environ.get("VTON_REMOTE_GPU_TOKEN")
        headers = {"Content-Type": "image/png", "X-VTON-Seed": str(seed),
                   "X-VTON-Top-Anchor": "1" if top_anchored else "0",
                   "X-VTON-Align-Pose": "1" if align_pose else "0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(self.remote_url, data=image.tobytes(), headers=headers)
        with urlopen(request, timeout=self.remote_timeout) as response:
            packet = response.read(8 << 20)
            digest = response.headers.get("X-VTON-LoRA-SHA256")
        if self.expected_lora_sha256 is None:
            self.expected_lora_sha256 = sha256(self.lora)
        if digest != self.expected_lora_sha256:
            raise ValueError("Remote worker returned a different LoRA checkpoint")
        image = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != rgb.shape:
            raise ValueError("Remote worker returned an invalid RGB shape")
        self.loaded_lora_sha256 = digest
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def prepare(self):
        if self.net is not None:
            return
        from training.archive import sha256
        from training.fashn_v15 import BASE_SHA256, NATIVE, FashnV15

        weights = self.base_weights / "model.safetensors"
        if sha256(weights) != BASE_SHA256:
            raise ValueError("The local FASHN weights have the wrong SHA-256")
        with Image.open(self.garment) as base:
            cloth = Image.new("RGB", base.size, "white")
            cloth.paste(base, mask=base.getchannel("A"))
        if self.device == "coreml":
            from engine.fashn_coreml import FashnCoreML
            net = FashnCoreML(self.base_weights, self.lora, cloth, self.shape or NATIVE,
                              self.source, self.coreml_cache)
            self.settings, self.loaded_lora_sha256 = net.settings, net.lora_sha256
        else:
            from training.distill_fashn_lora import load_lora
            net = FashnV15(self.base_weights, cloth, self.device, self.shape or NATIVE,
                          source=self.source, cooperative=True)
            self.settings = load_lora(net.core, self.lora, merge=True)
            self.loaded_lora_sha256 = sha256(self.lora)
        self.net = net

    def make(self, rgb, parse, points, seed, sequence):
        with self.lock:
            start = perf_counter()
            h, w = rgb.shape[:2]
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
            changed = self.sample(original, seed, top_anchored=top_anchored, align_pose=align_pose)
            if self.semantic_parser is None:
                from training.real_sources_v31 import SemanticParser
                self.semantic_parser = SemanticParser()
            full = rgb.copy()
            full[y0:y1, x0:x1] = changed
            parsed = self.semantic_parser(full)
            alpha = edit_matte(rgb, full, parse, parsed)
            alpha[:y0], alpha[y1:], alpha[:, :x0], alpha[:, x1:] = 0, 0, 0, 0
            shaded = full.astype(np.float32) * (alpha[..., None] / 255)
            return Keyframe(small_gray(rgb), shaded, alpha, sequence,
                            (perf_counter() - start) * 1000, perf_counter(), pose_aligned=align_pose)


class LiveMirror:
    def __init__(self, renderer, seed):
        self.renderer = renderer
        self.seed = seed
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.previous = self.current = None
        self.task = None
        self.fade_frames = FADE_FRAMES
        self.min_interval = .12
        self.last_request = -float("inf")
        self.last_error = None

    def prime(self, rgb, rgba, sequence):
        pixels = np.frombuffer(rgba, dtype=np.uint8).reshape(*rgb.shape[:2], 4)
        alpha = pixels[..., 3].astype(np.float32) / 255
        premultiplied = (pixels[..., :3].astype(np.float32) / 255) * alpha[..., None]
        self.current = Keyframe(small_gray(rgb), premultiplied, alpha, sequence, 0., perf_counter(), generated=False)

    def submit(self, rgb, parse, points, sequence, *, gray=None):
        start = perf_counter()
        if self.task is not None and self.task.done():
            try:
                newest = self.task.result()
                self.previous, self.current = self.current, newest
                self.fade_frames = 0
                self.last_error = None
            except Exception as error:
                if self.last_error != str(error):
                    log.warning("Could not generate a FASHN keyframe (%s)", type(error).__name__)
                self.last_error = str(error)
            finally:
                self.task = None
        if points is None or not self.renderer.ready() or self.task is not None or start - self.last_request < self.min_interval:
            return
        if self.last_error and start - self.last_request < 2:
            return
        if self.current is not None:
            if self.current.alpha.shape != rgb.shape[:2]:
                self.previous = self.current = None
            elif self.current.generated:
                frame_gray = small_gray(rgb) if gray is None else gray
                delta = cv2.mean(cv2.absdiff(frame_gray, self.current.gray))[0]
                if delta <= 3.5:
                    return
        self.last_request = start
        self.task = asyncio.create_task(asyncio.to_thread(self.renderer.make, rgb.copy(), parse.copy(),
                                                        points.copy(), self.seed, sequence))

    def warp(self, key, curr, width, height):
        # remap expects destination-to-source coordinates. DIS therefore runs
        # from the current camera frame back to the original keyframe.
        flow = self.flow.calc(curr, key.gray, None)
        moved = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
        xx, yy = map_coordinates(width, height)
        left, top, right, bottom = key.support
        min_x, max_x, _, _ = cv2.minMaxLoc(flow[..., 0])
        min_y, max_y, _, _ = cv2.minMaxLoc(flow[..., 1])
        # The extrema bound the bilinear flow field. Allow a two-pixel halo for remap interpolation.
        x0 = max(0, min(width, left - int(np.ceil(max_x * width / FLOW_SIZE[0])) - 2))
        x1 = max(x0, min(width, right - int(np.floor(min_x * width / FLOW_SIZE[0])) + 2))
        y0 = max(0, min(height, top - int(np.ceil(max_y * height / FLOW_SIZE[1])) - 2))
        y1 = max(y0, min(height, bottom - int(np.floor(min_y * height / FLOW_SIZE[1])) + 2))
        region = np.s_[y0:y1, x0:x1]
        rgba = np.empty((y1 - y0, x1 - x0, 4), dtype=np.float32)
        if x1 > x0 and y1 > y0:
            mx = xx[region] + moved[region][..., 0] * width / FLOW_SIZE[0]
            my = yy[region] + moved[region][..., 1] * height / FLOW_SIZE[1]
            cv2.remap(key.premultiplied_rgba, mx, my, cv2.INTER_LINEAR, dst=rgba,
                      borderMode=cv2.BORDER_CONSTANT)
        qx, qy = map_coordinates(*FLOW_SIZE)
        aligned_gray = cv2.remap(key.gray, qx + flow[..., 0], qy + flow[..., 1], cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
        alpha = np.zeros((height, width), dtype=np.float32)
        alpha[region] = rgba[..., 3]
        foreground = cv2.compare(cv2.resize(alpha, FLOW_SIZE, interpolation=cv2.INTER_AREA), .25, cv2.CMP_GT)
        residual = cv2.absdiff(curr, aligned_gray)
        score = cv2.mean(residual, mask=foreground)[0]
        return rgba, score, (x0, y0, x1, y1)

    def render(self, rgb, parse, points=None, *, gray=None, compact=False):
        if self.current is None or self.current.alpha.shape != rgb.shape[:2]:
            return None
        start = perf_counter()
        h, w = rgb.shape[:2]
        if gray is None:
            gray = small_gray(rgb)
        layer, residual, (x0, y0, x1, y1) = self.warp(self.current, gray, w, h)
        opacity = 1.
        if self.previous is None and self.fade_frames < FADE_FRAMES:
            self.fade_frames += 1
            opacity = self.fade_frames / FADE_FRAMES
        elif self.previous is not None and self.fade_frames < FADE_FRAMES:
            old_layer, _, (left, top, right, bottom) = self.warp(self.previous, gray, w, h)
            self.fade_frames += 1
            amount = self.fade_frames / FADE_FRAMES
            xmin, ymin, xmax, ymax = min(x0, left), min(y0, top), max(x1, right), max(y1, bottom)
            extent = (ymax - ymin, xmax - xmin, 4)
            if extent[0] and extent[1]:
                old_box = np.zeros(extent, dtype=np.float32)
                box = np.zeros_like(old_box)
                old_box[top - ymin:bottom - ymin, left - xmin:right - xmin] = old_layer
                box[y0 - ymin:y1 - ymin, x0 - xmin:x1 - xmin] = layer
                layer = cv2.addWeighted(old_box, 1 - amount, box, amount, 0, dst=box)
            x0, y0, x1, y1 = xmin, ymin, xmax, ymax
        if x0 == x1 or y0 == y1:
            empty = (np.empty((0, 0, 4), dtype=np.uint8), 0, 0) if compact else bytes(h * w * 4)
            return empty, (perf_counter() - start) * 1000
        identity = cv2.resize(np.maximum(parse[1], parse[3]), (w, h), interpolation=cv2.INTER_LINEAR)
        core = cv2.dilate((identity >= .50).astype(np.float32), np.ones((5, 5), dtype=np.uint8))
        protected = np.maximum(identity, core)
        if residual >= 18.:
            scene = cv2.resize(parse[0], (w, h), interpolation=cv2.INTER_LINEAR)
            protected = np.maximum(protected, np.clip((scene - .79) / .16, 0, 1))
        arms = forearm_keepout(parse, points, w, h)
        if arms is not None:
            protected = np.maximum(protected, arms)
        region = np.s_[y0:y1, x0:x1]
        image, alpha = layer[..., :3], layer[..., 3]
        denominator = cv2.max(alpha, 1e-5)
        color = cv2.divide(image, cv2.merge((denominator, denominator, denominator)))
        rgb_patch = cv2.convertScaleAbs(color, alpha=255.)
        alpha_mask = cv2.convertScaleAbs(cv2.multiply(alpha, 1 - protected[region]), alpha=255. * opacity)
        if compact:
            rgba = np.empty((y1 - y0, x1 - x0, 4), dtype=np.uint8)
            cv2.mixChannels([rgb_patch, alpha_mask], [rgba], (0, 0, 1, 1, 2, 2, 3, 3))
            return (rgba, x0, y0), (perf_counter() - start) * 1000
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        cv2.mixChannels([rgb_patch, alpha_mask], [rgba[region]], (0, 0, 1, 1, 2, 2, 3, 3))
        return rgba.tobytes(), (perf_counter() - start) * 1000

    async def shutdown(self):
        # A thread already inside diffusion must complete; do not block a
        # disconnected browser tab or admit a second keyframe onto that GPU.
        if self.task is not None:
            self.task.add_done_callback(_drain)


def _drain(task):
    if not task.cancelled():
        task.exception()
