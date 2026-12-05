"""Asynchronous FASHN keyframes and per-frame CPU optical-flow composition."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import lru_cache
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
FADE_FRAMES = 5
FRESH_SECONDS = 2.5


@dataclass(slots=True)
class Keyframe:
    gray: np.ndarray
    premultiplied: np.ndarray
    alpha: np.ndarray
    sequence: int
    elapsed_ms: float
    ready_at: float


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


@lru_cache(maxsize=4)
def map_coordinates(width, height):
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return xx, yy


class NativeParseSession:
    """One in-flight CPU parser job per stream; frame processing uses the latest map."""

    def __init__(self, parser):
        self.parser = parser
        self.latest, self.task = None, None
        self.last_submit = -float("inf")
        self.last_result = -float("inf")
        self.input_shape = None

    def submit(self, pixels):
        now = perf_counter()
        shape_changed = self.input_shape != pixels.shape[:2]
        if shape_changed:
            self.latest = None
            self.input_shape = pixels.shape[:2]
        if self.task is not None and self.task.done():
            shape, captured, maps = self.task.result()
            if shape == self.input_shape:
                self.latest, self.last_result = maps, captured
            self.task = None
        if self.task is None and now - self.last_submit >= 1. / 15:
            self.last_submit = now
            self.task = asyncio.create_task(asyncio.to_thread(self._parse, pixels, now))
        return self.latest if now - self.last_result < .4 else None

    def _parse(self, rgb, captured):
        return rgb.shape[:2], captured, self.parser(rgb)

    def close(self):
        if self.task is not None:
            self.task.add_done_callback(_drain)


class KeyframeRenderer:
    def __init__(self, base_weights, lora, source, garment, remote_url=None, shape=None, device="mps"):
        self.base_weights, self.lora = Path(base_weights), Path(lora)
        self.source, self.garment = source, Path(garment)
        self.device, self.shape = device, shape
        self.remote_url = remote_url
        if remote_url:
            url = urlparse(remote_url)
            local = url.hostname in ("127.0.0.1", "localhost", "::1")
            if url.username or url.password or (url.scheme != "https" and not (url.scheme == "http" and local)):
                raise ValueError("Keyframe worker URL must use HTTPS or local HTTP")
        self.net = None
        self.semantic_parser = None
        self.lock = threading.Lock()

    def ready(self):
        return bool(self.remote_url or (self.lora.is_file() and (self.base_weights / "model.safetensors").is_file()))

    def sample(self, rgb, seed):
        if self.remote_url:
            ok, image = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError("Could not encode keyframe")
            token = os.environ.get("VTON_REMOTE_GPU_TOKEN")
            headers = {"Content-Type": "image/png", "X-VTON-Seed": str(seed)}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            request = Request(self.remote_url, data=image.tobytes(), headers=headers)
            with urlopen(request, timeout=30) as response:
                packet = response.read(8 << 20)
            image = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != rgb.shape:
                raise ValueError("Remote worker returned an invalid RGB shape")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.net is None:
            from training.archive import sha256
            from training.distill_fashn_lora import load_lora
            from training.fashn_v15 import BASE_SHA256, NATIVE, FashnV15
            weights = self.base_weights / "model.safetensors"
            if sha256(weights) != BASE_SHA256:
                raise ValueError("The local FASHN weights have the wrong SHA-256")
            with Image.open(self.garment) as base:
                cloth = Image.new("RGB", base.size, "white")
                cloth.paste(base, mask=base.getchannel("A"))
            net = FashnV15(self.base_weights, cloth, self.device, self.shape or NATIVE, source=self.source)
            self.settings = load_lora(net.core, self.lora, merge=True)
            self.net = net
        result, _ = self.net.generate([rgb], [seed], int(self.settings["steps"]), guidance=1.)
        return np.asarray(result[0])

    def make(self, rgb, parse, points, seed, sequence):
        with self.lock:
            start = perf_counter()
            h, w = rgb.shape[:2]
            x0, y0, x1, y1 = visible_roi(parse, points, w, h)
            original = rgb[y0:y1, x0:x1]
            changed = self.sample(original, seed)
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
                            (perf_counter() - start) * 1000, perf_counter())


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
        self.last_latency = None
        self.last_error = None
        self.source = "waiting_for_keyframe"

    def submit(self, rgb, parse, points, sequence):
        start = perf_counter()
        if self.task is not None and self.task.done():
            try:
                newest = self.task.result()
                self.previous, self.current = self.current, newest
                self.fade_frames = 0 if self.previous is not None else FADE_FRAMES
                self.last_latency = newest.elapsed_ms
                self.last_error = None
            except Exception as error:
                self.last_error = str(error)
            finally:
                self.task = None
        if not self.renderer.ready() or self.task is not None or start - self.last_request < self.min_interval:
            return
        if self.last_error and start - self.last_request < 2:
            return
        if self.current is not None and start - self.last_request < .65:
            delta = cv2.absdiff(small_gray(rgb), self.current.gray).mean()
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
        mx = xx + moved[..., 0] * width / FLOW_SIZE[0]
        my = yy + moved[..., 1] * height / FLOW_SIZE[1]
        premultiplied = cv2.remap(key.premultiplied, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        alpha = cv2.remap(key.alpha, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return premultiplied, alpha

    def render(self, rgb, parse):
        if self.current is None or perf_counter() - self.current.ready_at > FRESH_SECONDS:
            return None
        start = perf_counter()
        h, w = rgb.shape[:2]
        gray = small_gray(rgb)
        image, alpha = self.warp(self.current, gray, w, h)
        if self.previous is not None and self.fade_frames < FADE_FRAMES:
            old_image, old_alpha = self.warp(self.previous, gray, w, h)
            self.fade_frames += 1
            amount = self.fade_frames / FADE_FRAMES
            image = cv2.addWeighted(old_image, 1 - amount, image, amount, 0)
            alpha = cv2.addWeighted(old_alpha, 1 - amount, alpha, amount, 0)
        identity = cv2.resize(np.maximum(parse[1], parse[3]), (w, h), interpolation=cv2.INTER_LINEAR)
        core = cv2.dilate((identity >= .50).astype(np.float32), np.ones((5, 5), dtype=np.uint8))
        head = np.maximum(identity, core)
        denominator = cv2.max(alpha, 1e-5)
        color = cv2.divide(image, cv2.merge((denominator, denominator, denominator)))
        rgb_patch = cv2.convertScaleAbs(color, alpha=255.)
        alpha_mask = cv2.convertScaleAbs(cv2.multiply(alpha, 1 - head), alpha=255.)
        rgba = cv2.merge((*cv2.split(rgb_patch), alpha_mask))
        self.source = "fashn_optical_flow"
        return rgba.tobytes(), (perf_counter() - start) * 1000

    async def shutdown(self):
        # A thread already inside diffusion must complete; do not block a
        # disconnected browser tab or admit a second keyframe onto that GPU.
        if self.task is not None:
            self.task.add_done_callback(_drain)


def _drain(task):
    if not task.cancelled():
        task.exception()
