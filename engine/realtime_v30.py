"""Full-frame V3 loopback service for FP16 MPS and binary RGB/RGBA frames."""
from __future__ import annotations

import argparse
import json
import asyncio
import logging
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from hashlib import sha256 as digest
from io import BytesIO
import os
from pathlib import Path
import struct
import sys
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import uvicorn

from engine.realtime_server import GARMENT, ROOT, StreamState
from training.archive import sha256
from training.coordinates import POSE_FLOATS, canonical_garment, canonical_garment_anchors
from training.pf_warp_tryon_model import fuse_student_for_inference
from training.pf_warp_tryon_v30 import PFWarpTryOnV30
from training.pose_and_losses import compute_uv_prior_v30, pose_geometry_v30, rasterize_pose_10ch_torch

PROTO = "pfwarp-v30"
V31_PROTO = "pfwarp-v31"
LIVEMIRROR_PROTO = "fashn-livemirror-v4"
LIVEMIRROR_HD_PROTO = "fashn-livemirror-v7"
PARSE_SHAPES = {(576, 320): (54, 96), (384, 576): (96, 64)}
MAGIC = b"VTON"
VERSION = 3
SHAPES = {(576, 320), (384, 576)}  # (width, height) on the wire
REQUEST = struct.Struct("<4sBBHH2xId")
RESPONSE = struct.Struct("<4sBBHH2xIdff")
PATCH_BOUNDS = struct.Struct("<4H")
PIXELS = REQUEST.size + 4 * POSE_FLOATS
HD_ROI = struct.Struct("<4H2I")
MAX_HD_BYTES = 665600
MAX_BYTES = max(MAX_HD_BYTES, PIXELS + max(w * h * 3 + 6 * int(np.prod(PARSE_SHAPES[w, h])) for w, h in SHAPES))
WEIGHTS = ROOT / "artifacts_archive/v30/checkpoints/student_v30_fused_fp16.safetensors"
V31_WEIGHTS = ROOT / "artifacts_archive/v30/checkpoints/student_v31_fused_fp16.safetensors"
ORIGINS = {"http://127.0.0.1:8768", "http://localhost:8768", "http://127.0.0.1:8770"}


def prioritize_live_tracking():
    if sys.platform == "darwin":
        import ctypes

        setter = ctypes.CDLL(None).pthread_set_qos_class_self_np
        setter.argtypes = (ctypes.c_uint, ctypes.c_int)
        setter.restype = ctypes.c_int
        setter(0x19, 0)  # QOS_CLASS_USER_INITIATED in the Darwin SDK.


def warmup_pose():
    pts = np.zeros((33, 4), dtype=np.float32)
    pts[0] = (.50, -.04, 0, .01)
    pts[11] = (.78, .37, 0, .95)
    pts[12] = (.22, .38, 0, .95)
    pts[13] = (.87, .62, -.02, .90)
    pts[14] = (.16, .62, -.02, .90)
    pts[15] = (.84, .91, -.04, .85)
    pts[16] = (.19, .92, -.04, .85)
    return pts



def dense_pose(points, geometry, height, width):
    return rasterize_pose_10ch_torch(points, height, width, geometry, v30=True)


def garment_grid(points, anchors, geometry, height, width, coefficients):
    return compute_uv_prior_v30(points, anchors, height, width, geometry, coefficients)


def patch_payload(patch, width, height):
    pixels = np.frombuffer(patch, dtype=np.uint8).reshape(height, width, 4)
    return bounded_patch_payload(pixels, width, height, 0, 0)


def bounded_patch_payload(pixels, width, height, offset_x, offset_y):
    import cv2

    if not pixels.size:
        return PATCH_BOUNDS.pack(0, 0, 0, 0)
    x, y, w, h = cv2.boundingRect(pixels[..., 3])
    if not w or not h:
        return PATCH_BOUNDS.pack(0, 0, 0, 0)
    if w == width and h == height:
        return pixels.tobytes()
    return PATCH_BOUNDS.pack(x + offset_x, y + offset_y, w, h) + pixels[y:y + h, x:x + w].tobytes()


class RealtimeEngineV30:
    def __init__(self, weights=WEIGHTS, compile_geometry=True, *, raft_scale=None, synthesis_scale=None):
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        with safe_open(weights, framework="pt") as file:
            metadata = file.metadata() or {}
        self.architecture = metadata.get("architecture")
        self.semantic = self.architecture == "PFWarpTryOnV31"
        self.scales = None
        self.weights_sha256 = sha256(weights)
        if self.semantic:
            from training.pf_warp_tryon_v31 import PFWarpTryOnV31
            config = json.loads(metadata["config"])
            for name, override in (("raft_scale", raft_scale), ("synthesis_scale", synthesis_scale)):
                if override is not None:
                    config[name] = override
            self.scales = {name: config.get(name, 1.) for name in ("raft_scale", "synthesis_scale")}
            net = PFWarpTryOnV31(**config, pretrained=False)
        elif self.architecture == "PFWarpTryOnV30":
            if raft_scale is not None or synthesis_scale is not None:
                raise ValueError("Pretrained feature scales require a V3.1 checkpoint")
            net = PFWarpTryOnV30()
        else:
            raise ValueError("Checkpoint was not exported by a V3 trainer")
        net = fuse_student_for_inference(net.eval())
        net.load_state_dict(load_file(weights), strict=True)
        self.coefficients = net.uv_coefficients.clone().to("mps", torch.float32)
        self.model = net.to(device="mps", dtype=torch.float16, memory_format=torch.channels_last)
        with Image.open(GARMENT) as source:
            garment = canonical_garment(source)
        self.garment = self.tensor(np.array(garment, copy=True))
        self.anchors = torch.from_numpy(canonical_garment_anchors(garment)).to("mps")
        self.raster = torch.compile(dense_pose, fullgraph=True, dynamic=False) if compile_geometry else dense_pose
        self.grid = torch.compile(garment_grid, fullgraph=True, dynamic=False) if compile_geometry else garment_grid
        self.condition_mode = "mps_inductor" if compile_geometry else "mps_eager"
        self.start = torch.mps.Event(enable_timing=True)
        self.end = torch.mps.Event(enable_timing=True)
        try:
            self.warmup()
        except (torch._dynamo.exc.TorchDynamoException, RuntimeError):
            if not compile_geometry:
                raise
            self.raster = dense_pose
            self.grid = garment_grid
            self.condition_mode = "mps_eager"
            self.warmup()

    def warmup(self):
        points = warmup_pose()
        for w, h in sorted(SHAPES):
            image = np.zeros((h, w, 3), dtype=np.uint8)
            stream = StreamState()
            parse = np.zeros((6, *PARSE_SHAPES[w, h]), dtype=np.float32) if self.semantic else None
            if parse is not None:
                parse[0] = 1.
            for _ in range(5):
                self.infer(image, points, stream, parse)
            torch.mps.synchronize()

    @staticmethod
    def tensor(rgb):
        return (torch.from_numpy(rgb).permute(2, 0, 1)[None]
                .to(device="mps", dtype=torch.float16, memory_format=torch.channels_last)
                .mul_(1 / 255))

    @torch.inference_mode()
    def predict(self, rgb, points, stream, alpha, semantic=None, *, compose=False):
        image = self.tensor(rgb)
        landmarks = torch.from_numpy(points)[None]
        coords = landmarks.to("mps")
        h, w = rgb.shape[:2]
        # Keep the 33-point reduction separate from the compiled dense kernels.
        # Inductor's MPS scheduler cannot combine these data-dependent branches.
        geometry = tuple(field.to("mps") for field in pose_geometry_v30(landmarks, h, w))
        terms = self.raster(coords, geometry, h, w), self.grid(coords, self.anchors, geometry, h, w, self.coefficients)
        options = dict(prev_flow=stream.flow, prev_shading=stream.shading, flow_ema_alpha=alpha,
                       compose_output=compose, conditions=terms)
        if self.semantic:
            options["semantic"] = torch.from_numpy(semantic)[None].to("mps", torch.float16)
        return self.model(image, coords, self.garment, self.anchors, **options)

    @torch.inference_mode()
    def infer(self, rgb, points, stream, semantic=None):
        begin = perf_counter()
        alpha = 1.
        if stream.points is not None:
            good = (points[11:17, 3] >= .25) & (stream.points[11:17, 3] >= .25)
            shift = np.linalg.norm((points[11:17] - stream.points[11:17])[good, :2], axis=1)
            if shift.size:
                alpha = float(np.clip(np.median(shift) / .035, .47, .96))
        if stream.flow is not None and stream.flow.shape[-2:] != rgb.shape[:2]:
            stream = StreamState()
        self.start.record()
        outputs = self.predict(rgb, points, stream, alpha, semantic)
        self.end.record()
        stream.points, stream.flow, stream.shading = points, outputs["flow"], outputs["shading"]
        patch = torch.cat((outputs["edit_rgb"].clamp(0, 1), outputs["edit_alpha"].clamp(0, 1)), dim=1)
        pixels = patch[0].permute(1, 2, 0).mul(255).round().to(torch.uint8).contiguous().cpu()
        return pixels.numpy().tobytes(), self.start.elapsed_time(self.end), (perf_counter() - begin) * 1000


def decode_request(packet, protocol=PROTO, *, copy_pixels=True):
    if len(packet) < PIXELS:
        raise ValueError("Incomplete VTON packet")
    magic, version, flags, w, h, frame_id, sent = REQUEST.unpack_from(packet)
    if protocol == LIVEMIRROR_HD_PROTO:
        return decode_hd_request(packet)
    semantic = protocol in (V31_PROTO, LIVEMIRROR_PROTO)
    if (magic != MAGIC or version != (4 if semantic else VERSION)
            or flags not in ((0, 1) if semantic else (0,)) or (w, h) not in SHAPES):
        raise ValueError("Invalid VTON frame header")
    parse_shape = (6, *PARSE_SHAPES[w, h])
    n_rgb = w * h * 3
    n_semantic = int(np.prod(parse_shape)) if flags & 1 else 0
    if len(packet) != PIXELS + n_rgb + n_semantic or not np.isfinite(sent):
        raise ValueError("Invalid VTON frame length or timestamp")
    coords = np.frombuffer(packet, dtype="<f4", count=POSE_FLOATS, offset=REQUEST.size).reshape(33, 4)
    if not np.isfinite(coords).all() or np.abs(coords).max() > 9:
        raise ValueError("Invalid pose conditions")
    pixels = np.frombuffer(packet, dtype=np.uint8, count=n_rgb, offset=PIXELS).reshape(h, w, 3)
    parse = None
    if n_semantic:
        proba = np.frombuffer(packet, dtype=np.uint8, offset=PIXELS + n_rgb).reshape(parse_shape)
        parse = proba.astype(np.float32) / 255.
        if abs(parse.sum(0).mean() - 1) > .22:
            raise ValueError("Invalid probability map")
    if (coords[11:13, 3] < .35).any():
        if not semantic:
            raise ValueError("Missing shoulders")
        coords = None
    return w, h, frame_id, sent, pixels.copy() if copy_pixels else pixels, coords.copy() if coords is not None else None, parse


def tracking_size(width, height):
    return (320, 180) if width >= height else (180, 320)


def decode_hd_request(packet):
    import cv2

    first_image = PIXELS + HD_ROI.size
    if not PIXELS < len(packet) <= MAX_HD_BYTES:
        raise ValueError("Invalid HD packet size")
    magic, version, flags, w, h, frame_id, sent = REQUEST.unpack_from(packet)
    if (magic != MAGIC or version != 4 or flags not in (2, 4, 6) or not np.isfinite(sent)
            or min(w,h) < 320 or max(w,h) > 1280 or w*h > 1280*720):
        raise ValueError("Invalid HD frame")
    coords = np.frombuffer(packet,dtype="<f4",count=POSE_FLOATS,offset=REQUEST.size).reshape(33,4)
    if not np.isfinite(coords).all() or np.abs(coords).max() > 9:
        raise ValueError("Invalid HD pose")
    points = coords.copy() if (coords[11:13,3] >= .35).all() else None
    if flags == 4:
        sw, sh = tracking_size(w, h)
        if len(packet) != PIXELS + sw * sh * 3:
            raise ValueError("Invalid raw tracking raster")
        pixels = np.frombuffer(packet, dtype=np.uint8, offset=PIXELS).reshape(sh, sw, 3)
        return w, h, frame_id, sent, pixels, points, None
    if len(packet) <= first_image:
        raise ValueError("Missing HD payload")
    left, top, rw, rh, jpeg_bytes, context_bytes = HD_ROI.unpack_from(packet, PIXELS)
    full = (left, top, rw, rh) == (0, 0, w, h)
    if (not rw or not rh or left+rw > w or top+rh > h or not jpeg_bytes
            or first_image+jpeg_bytes+context_bytes != len(packet) or full == bool(context_bytes)):
        raise ValueError("Invalid HD ROI")

    def jpeg(offset, length, size):
        encoded = memoryview(packet)[offset:offset+length]
        try:
            with Image.open(BytesIO(encoded), formats=["JPEG"]) as image:
                if image.size != size:
                    raise ValueError("JPEG dimensions differ from its declared ROI")
            rgb = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION)
            if rgb is None or rgb.shape[:2] != size[::-1]:
                raise ValueError("Could not decode HD JPEG")
            return rgb
        except (OSError, Image.DecompressionBombError, cv2.error) as error:
            raise ValueError("Invalid HD JPEG") from error

    pixels = jpeg(first_image, jpeg_bytes, (rw,rh))
    if not full:
        context_size = (160,90) if w >= h else (90,160)
        if flags == 6:
            if context_bytes != context_size[0] * context_size[1] * 3:
                raise ValueError("Invalid raw HD context raster")
            context = np.frombuffer(packet, dtype=np.uint8, offset=first_image+jpeg_bytes).reshape(*context_size[::-1], 3)
        else:
            context = jpeg(first_image+jpeg_bytes,context_bytes,context_size)
        native = cv2.resize(context,(w,h),interpolation=cv2.INTER_LINEAR)
        native[top:top+rh,left:left+rw] = pixels
        pixels = native
    return w, h, frame_id, sent, pixels, points, None


def decode_hd_capture(packet):
    import cv2

    frame = decode_hd_request(packet)
    return frame, cv2.resize(frame[4], tracking_size(*frame[:2]), interpolation=cv2.INTER_AREA)


PARSE_REUSE_SECONDS = 2.5
PARSE_REUSE_LIMIT = 8


def recent_parse(cache, key, now):
    for expired in [key for key, value in cache.items() if now - value.captured >= PARSE_REUSE_SECONDS]:
        del cache[expired]
    return cache.get(key)


def remember_parse(cache, key, snapshot, now):
    previous = recent_parse(cache, key, now)
    if now - snapshot.captured >= PARSE_REUSE_SECONDS or (previous and previous.captured >= snapshot.captured):
        return
    if key in cache:
        del cache[key]
    cache[key] = snapshot
    if len(cache) > PARSE_REUSE_LIMIT:
        del cache[next(iter(cache))]


def create_service(weights, origins=ORIGINS, keyframe_renderer=None, *, fast_tracking=False, parser_utility=False,
                   pipelined_tracking=False, tracking_alpha16=False,
                   raft_scale=None, synthesis_scale=None,
                   garment_library=None):
    standalone = weights is None
    experience_v70 = getattr(keyframe_renderer, "experience_v70", False)
    if standalone and keyframe_renderer is None:
        raise ValueError("Standalone LiveMirror needs FASHN weights or a keyframe worker")
    if garment_library is not None and getattr(keyframe_renderer, "hybrid_official", False):
        keyframe_renderer.garment_category = (lambda identifier: garment_library.category(identifier)
                                              if identifier in garment_library.catalog else "upload"
                                              ) if experience_v70 else garment_library.category
        if keyframe_renderer.mlx_options.get("garment_cache_dir"):
            # The first page contains 12 previews. Uploads and evaluation
            # garments are excluded from startup conditioning.
            items = [(identifier, path) for identifier, (row, path) in garment_library.catalog.items()
                     if row["split"] == "train"]
            keyframe_renderer.prewarm_garments = tuple(reversed(items[:12]))
    @asynccontextmanager
    async def lifespan(app):
        if keyframe_renderer:
            import cv2
            # DIS works on 320x180 frames. A single OpenCV worker avoids a
            # parallel queue barrier competing with camera and keyframe work.
            cv2.setNumThreads(1)
            prioritize_live_tracking()
            asyncio.get_running_loop().set_default_executor(
                ThreadPoolExecutor(max_workers=4, initializer=prioritize_live_tracking))
        app.state.engine = None if standalone else await asyncio.to_thread(
            RealtimeEngineV30, weights, raft_scale=raft_scale, synthesis_scale=synthesis_scale)
        if standalone or app.state.engine.semantic:
            from training.real_sources_v31 import SemanticParser
            app.state.native_parser = await asyncio.to_thread(SemanticParser)
            if keyframe_renderer is not None and keyframe_renderer.semantic_parser is None:
                keyframe_renderer.semantic_parser = app.state.native_parser
        app.state.gpu = asyncio.Lock()
        app.state.times = defaultdict(lambda: deque(maxlen=600))
        app.state.keyframes = deque(maxlen=600)
        app.state.tracking_stages = deque(maxlen=600)
        app.state.switch_trace = deque(maxlen=120)
        app.state.switch_trace_progress = deque(maxlen=40)
        app.state.keyframe_warmup = None
        app.state.recent_parses = {}
        app.state.parse_executor = None
        app.state.render_executor = None
        if pipelined_tracking:
            app.state.render_executor = ThreadPoolExecutor(max_workers=2, initializer=prioritize_live_tracking,
                                                            thread_name_prefix="live-render")
        if parser_utility:
            from engine.livemirror_engine import keyframe_thread_qos
            app.state.parse_executor = ThreadPoolExecutor(max_workers=1, initializer=keyframe_thread_qos,
                                                           thread_name_prefix="live-parse")
        if keyframe_renderer:
            keyframe_renderer.start()
        try:
            if getattr(keyframe_renderer, "warm_on_start", False):
                warmup = asyncio.get_running_loop().run_in_executor(keyframe_renderer.executor, keyframe_renderer.warm_local)
                app.state.keyframe_warmup = warmup
                def check_warmup(task):
                    if not task.cancelled() and (error := task.exception()) is not None:
                        logging.getLogger(__name__).warning("Local keyframe warmup failed: %s", error)

                warmup.add_done_callback(check_warmup)
            yield
        finally:
            if keyframe_renderer:
                keyframe_renderer.close()
            if app.state.parse_executor:
                app.state.parse_executor.shutdown(wait=True, cancel_futures=True)
            if app.state.render_executor:
                app.state.render_executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)
    if garment_library is not None:
        from engine.garment_library import garment_bytes

        app.add_middleware(CORSMiddleware, allow_origins=sorted(origins), allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])

        @app.get("/garments")
        async def garments():
            return garment_library.list()

        @app.get("/garments/{identifier}")
        async def garment_preview(identifier: str):
            try:
                path = garment_library.path(identifier)
            except KeyError as error:
                raise HTTPException(404, "Unknown garment ID") from error
            return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

        @app.post("/garments")
        async def upload_garment(request: Request):
            if request.headers.get("origin") not in origins:
                raise HTTPException(403, "Unrecognized try-on frontend")
            started = perf_counter()
            payload = await garment_bytes(request)
            received = perf_counter()
            try:
                identifier = await asyncio.to_thread(garment_library.upload, payload)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            return {"garment_id": identifier, "body_ms": (received-started)*1000,
                    "matte_and_encode_ms": (perf_counter()-received)*1000}

        @app.post("/garment/select")
        async def select_garment(request: Request, selection: dict[str, str]):
            if request.headers.get("origin") not in origins:
                raise HTTPException(403, "Unrecognized try-on frontend")
            identifier = selection.get("garment_id", "")
            try:
                garment_library.path(identifier)
            except KeyError as error:
                raise HTTPException(404, "Unknown garment ID") from error
            return {"garment_id": identifier}

    @app.get("/health")
    async def health():
        engine = app.state.engine
        live_version = "v50" if getattr(keyframe_renderer, "native_webcam", False) else "v43"
        if getattr(keyframe_renderer, "agnostic_mode", None) == "v53":
            live_version = "v53"
        if garment_library is not None and getattr(keyframe_renderer, "device", None) != "mlx":
            live_version = "v60"
        if experience_v70:
            live_version = "v70"
        return {"ready": True, "device": getattr(keyframe_renderer, "device", "mps") if standalone else "mps", "dtype": "float16",
                "model_version": live_version if standalone else ("v31" if engine.semantic else "v30"),
                "shapes": sorted(SHAPES | ({(1280,720),(720,1280)} if experience_v70 else set())),
                "hd_roi": bool(experience_v70), "hd_transport": "dual-rate-rgb-roi-jpeg" if experience_v70 else None,
                "hd_framing": "wide-centered-desktop-extension" if experience_v70 else None,
                "conditioning": "semantic" if standalone else engine.condition_mode,
                "pretrained_feature_scales": None if standalone else engine.scales,
                "student_sha256": None if standalone else engine.weights_sha256,
                "lora_sha256": getattr(keyframe_renderer, "loaded_lora_sha256", None),
                "keyframe_backend": getattr(keyframe_renderer, "last_backend", None),
                "keyframe_steps": getattr(keyframe_renderer, "steps", None),
                "keyframe_recipe": "hybrid_official" if getattr(keyframe_renderer, "hybrid_official", False) else "legacy",
                "keyframe_worker_pid": getattr(getattr(keyframe_renderer, "worker", None), "pid", None),
                "keyframe_mlx_options": {key: value for key, value in getattr(keyframe_renderer, "mlx_options", {}).items()
                                         if key in ("yield_blocks", "layout", "compile_ops", "quantize", "detector_compute", "yield_sleep_ms")
                                         and value is not None},
                "fast_tracking": fast_tracking,
                "pipelined_tracking": pipelined_tracking,
                "tracking_alpha16": tracking_alpha16,
                "parser_utility": parser_utility,
                "keyframe_canvas_hw": getattr(keyframe_renderer, "shape", None),
                "keyframe_mlx_rope_scale": getattr(keyframe_renderer, "mlx_rope_scale", None)
                if getattr(keyframe_renderer, "device", None) == "mlx" else None,
                "keyframe_warming": app.state.keyframe_warmup is not None and not app.state.keyframe_warmup.done(),
                "garment_library_available": garment_library is not None,
                "remote_keyframes_configured": bool(getattr(keyframe_renderer, "remote_url", None)),
                "live_mirror": keyframe_renderer.ready() if keyframe_renderer else False}

    @app.get("/metrics")
    async def metrics():
        report = {shape: {"count": len(times), "model_ms": dict(zip(("p50", "p95"),
                          np.percentile(np.asarray(times)[:, 0], (50, 95)).tolist())),
                          "reply_ms": dict(zip(("p50", "p95"),
                          np.percentile(np.asarray(times)[:, 1], (50, 95)).tolist()))}
                for shape, times in app.state.times.items() if times}
        if keyframe_renderer:
            keyframes = app.state.keyframes
            report["fashn_keyframes"] = {"count": len(keyframes),
                                         "latest_ms": keyframes[-1][1] if keyframes else None,
                                         "seconds_since_last": perf_counter() - keyframes[-1][2] if keyframes else None,
                                         "ready_timestamps_s": [entry[2] for entry in keyframes],
                                         "face_alpha_max": max((entry[3] for entry in keyframes if entry[3] is not None),
                                                               default=None)}
            report["garment_conditioning"] = list(getattr(keyframe_renderer, "garment_conditioning", ()))
            report["keyframe_transport"] = getattr(keyframe_renderer, "keyframe_transport", None)
            if app.state.tracking_stages:
                stages = np.asarray(app.state.tracking_stages)
                report["fast_tracking_stages_ms"] = {
                    name: dict(zip(("p50", "p95"), np.percentile(stages[:, index], (50, 95)).tolist()))
                    for index, name in enumerate(("warp_and_fade", "protection", "encode"))
                }
            if hasattr(getattr(keyframe_renderer, "net", None), "memory_report"):
                report["keyframe_memory"] = keyframe_renderer.net.memory_report()
            elif getattr(keyframe_renderer, "keyframe_memory", None) is not None:
                report["keyframe_memory"] = keyframe_renderer.keyframe_memory
            report["switch_trace"] = list(app.state.switch_trace)
            report["switch_trace_progress"] = list(app.state.switch_trace_progress)
        return report

    @app.websocket("/ws")
    async def live(socket: WebSocket):
        engine = app.state.engine
        semantic = standalone or engine.semantic
        if standalone:
            allowed = (LIVEMIRROR_HD_PROTO, LIVEMIRROR_PROTO) if experience_v70 else (LIVEMIRROR_PROTO,)
        elif semantic:
            allowed = (V31_PROTO, LIVEMIRROR_PROTO) if keyframe_renderer else (V31_PROTO,)
        else:
            allowed = (PROTO,)
        protocol = next((tag for tag in socket.scope.get("subprotocols", ()) if tag in allowed), None)
        if socket.headers.get("origin") not in origins or protocol is None:
            await socket.close(code=1008)
            return
        hd = protocol == LIVEMIRROR_HD_PROTO
        if protocol in (LIVEMIRROR_PROTO, LIVEMIRROR_HD_PROTO):
            import secrets
            from engine.livemirror_engine import LiveMirror, body_context, small_gray
            identifier = socket.query_params.get("garment_id")
            garment = None
            if identifier is not None:
                try:
                    if garment_library is None:
                        raise KeyError(identifier)
                    garment = identifier, garment_library.path(identifier)
                except KeyError:
                    await socket.close(code=1008)
                    return
            # Each garment selection opens a new stream with empty warp state.
            mirror = LiveMirror(keyframe_renderer, secrets.randbits(62), garment=garment,
                                fast_tracking=fast_tracking, pipelined=pipelined_tracking,
                                tracking_alpha16=tracking_alpha16)
        else:
            mirror = None
        trace_id = socket.query_params.get("trace_id", "")
        traced = mirror is not None and trace_id.isascii() and trace_id.isalnum() and len(trace_id) <= 32
        opened_at = perf_counter()
        if traced:
            trace_progress = {"trace_id": trace_id, "garment_id": identifier, "received": 0, "replied": 0,
                              "superseded": 0}
            app.state.switch_trace_progress.append(trace_progress)
        if semantic:
            from engine.livemirror_engine import NativeParseSession, semantic_pose
            parser = NativeParseSession(app.state.native_parser, fast_tracking=fast_tracking and mirror is not None,
                                        parse_executor=app.state.parse_executor)
        else:
            parser = None
        await socket.accept(subprotocol=protocol)
        fast_mirror = fast_tracking and mirror is not None
        camera_session = socket.query_params.get("camera_session", "")
        if len(camera_session) != 32 or any(byte not in "0123456789abcdef" for byte in camera_session):
            camera_session = ""
        pending = asyncio.Queue(maxsize=6 if mirror is not None else 2)
        previous = StreamState()

        async def receive():
            last = 0
            while True:
                packet = await socket.receive_bytes()
                begin = perf_counter()
                hd_capture = hd and packet[5:6] in (b"\x02", b"\x06")
                decode_ms = None
                try:
                    if hd_capture:
                        frame, preview = await asyncio.to_thread(decode_hd_capture, packet)
                        decode_ms = (perf_counter()-begin)*1000
                    else:
                        frame = decode_request(packet, protocol, copy_pixels=not fast_mirror)
                        preview = frame[4]
                except ValueError:
                    await socket.close(code=1007)
                    return
                if traced:
                    trace_progress["received"] += 1
                    trace_progress.setdefault("socket_to_packet_ms", (begin-opened_at)*1000)
                    trace_progress.setdefault("first_frame_id", frame[2])
                    if hd:
                        lane = "hd_frames" if hd_capture else "raw_track_frames"
                        trace_progress[lane] = trace_progress.get(lane, 0) + 1
                        trace_progress["max_capture_packet_bytes"] = max(
                            len(packet), trace_progress.get("max_capture_packet_bytes", 0))
                        if not hd_capture:
                            trace_progress["raw_track_packet_bytes"] = len(packet)
                if frame[2] <= last:
                    await socket.close(code=1008)
                    return
                last = frame[2]
                if hd_capture and traced:
                    roi = HD_ROI.unpack_from(packet, PIXELS)[:4]
                    trace_progress["cropped_hd_frames"] = trace_progress.get("cropped_hd_frames", 0) + (
                        roi != (0,0,frame[0],frame[1]))
                    trace_progress["last_hd_roi"] = roi
                    trace_progress["max_hd_decode_ms"] = max(decode_ms, trace_progress.get("max_hd_decode_ms", 0.))
                await pending.put((frame, begin, preview, hd_capture))

        recorded_key = traced_key = None
        first_received = first_pose = None
        capture_hashes = {}
        first_native = True

        async def prepare_frame():
            nonlocal first_received, first_pose, first_native
            gray = None
            frame, begin, preview, hd_capture = await pending.get()
            w, h, frame_id, sent, pixels, points, parse = frame
            native = None
            if parser is not None and parse is None:
                if fast_mirror:
                    cache_key = (socket.headers["origin"], camera_session, w, h)
                    if first_native:
                        first_native = False
                        cached = recent_parse(app.state.recent_parses, cache_key, perf_counter()) if camera_session else None
                        if cached is not None and cached.shape != preview.shape[:2]:
                            cached = None
                        snapshot = await parser.bootstrap(preview, cached)
                        if traced:
                            trace_progress["first_parse"] = "cached" if cached is not None else "fresh"
                    else:
                        snapshot = parser.snapshot(preview)
                    if snapshot is not None:
                        if camera_session:
                            remember_parse(app.state.recent_parses, cache_key, snapshot, perf_counter())
                        native = parser, snapshot
                        parse = snapshot.maps
                else:
                    parse = parser.submit(preview)
            if points is None and parse is not None:
                points = native[1].fallback_pose if native is not None else semantic_pose(parse)
            if traced:
                if first_received is None:
                    first_received = begin
                if parse is not None:
                    trace_progress.setdefault("socket_to_parse_ms", (perf_counter()-opened_at)*1000)
                if first_pose is None and points is not None:
                    first_pose = perf_counter()
                    trace_progress["socket_to_pose_ms"] = (first_pose-opened_at)*1000
                if points is not None and identifier is not None and "socket_to_half_body_ms" not in trace_progress:
                    crop = body_context(points, w, h)
                    trace_progress["latest_framing"] = crop
                    if crop["half_body_supported"]:
                        trace_progress["socket_to_half_body_ms"] = (perf_counter()-opened_at)*1000
                    elif experience_v70 and crop["chest_up_supported"]:
                        trace_progress.setdefault("socket_to_chest_up_ms", (perf_counter()-opened_at)*1000)
            if mirror is not None and parse is not None:
                gray = small_gray(preview)
                previous_task = mirror.task if traced else None
                mirror.submit(pixels, parse, points, frame_id, gray=gray, native=native,
                              frame_size=(w, h), allow_keyframe=not hd or hd_capture)
                if traced and mirror.task is not None and mirror.task is not previous_task:
                    capture_hashes[frame_id] = digest(memoryview(pixels)).hexdigest()
                    trace_progress.setdefault("socket_to_queue_ms", (perf_counter()-opened_at)*1000)
                    trace_progress.setdefault("first_capture_id", frame_id)
                    if len(capture_hashes) > 8:
                        del capture_hashes[next(iter(capture_hashes))]
            return (w, h, frame_id, sent, preview, points, parse), begin, gray, native

        async def send_frame(frame, begin, key, tracked, stages):
            nonlocal recorded_key, traced_key
            w, h, frame_id, sent, pixels, points, parse = frame
            if tracked is not None:
                (layer, x, y), model_ms = tracked
                patch = bounded_patch_payload(layer, w, h, x, y)
                method = 1 if key.generated else 2
                if fast_mirror and stages is not None:
                    app.state.tracking_stages.append(stages)
            elif mirror is not None:
                patch, model_ms, method = PATCH_BOUNDS.pack(0, 0, 0, 0), 0., 3
            elif points is None or (semantic and parse is None):
                patch, model_ms, method = bytes(w * h * 4), 0., 3
            else:
                method = 0
                async with app.state.gpu:
                    job = asyncio.create_task(asyncio.to_thread(engine.infer, pixels, points, previous, parse))
                    try:
                        patch, model_ms, _ = await asyncio.shield(job)
                    except asyncio.CancelledError:
                        await job
                        raise
            server_ms = (perf_counter() - begin) * 1000
            app.state.times[f"{w}x{h} method={method}"].append((model_ms, server_ms))
            if key is not None and key.generated and key.sequence != recorded_key:
                recorded_key = key.sequence
                app.state.keyframes.append((recorded_key, key.elapsed_ms, key.ready_at, key.face_alpha))
            version = 4 if semantic else VERSION
            await socket.send_bytes(RESPONSE.pack(MAGIC, version, method, w, h, frame_id, sent, model_ms, server_ms) + patch)
            if traced:
                trace_progress["replied"] += 1
                trace_progress["last_reply_method"] = method
            if traced and method == 1 and len(patch) > PATCH_BOUNDS.size and key.sequence != traced_key:
                traced_key = key.sequence
                queue_ms = (key.ready_at-key.queued_at)*1000 - key.elapsed_ms
                app.state.switch_trace.append({"trace_id": trace_id, "garment_id": identifier,
                    "capture_id": key.sequence, "input_rgb_sha256": capture_hashes.get(key.sequence), "reply_id": frame_id,
                    "socket_to_packet_ms": (first_received-opened_at)*1000,
                    "packet_to_pose_ms": (first_pose-first_received)*1000 if first_pose is not None else None,
                    "socket_to_queue_ms": (key.queued_at-opened_at)*1000,
                    "queue_ms": max(0., queue_ms), "make_keyframe_ms": key.elapsed_ms,
                    "sample_ms": key.sample_ms, "face_alpha": key.face_alpha,
                    "stored_rgba_bytes": key.premultiplied_rgba.nbytes,
                    "sleeve_fallback": key.sleeve_fallback,
                    "ready_to_reply_ms": (perf_counter()-key.ready_at)*1000})

        async def reply():
            while True:
                frame, begin, gray, native = await prepare_frame()
                tracked = stages = key = None
                if mirror is not None and mirror.current is not None and frame[6] is not None:
                    key = mirror.current
                    tracked = await asyncio.to_thread(mirror.render, frame[4], frame[6], frame[5],
                                                      gray=gray, compact=True, native=native, frame_size=frame[:2])
                    stages = mirror.last_tracking_stages
                await send_frame(frame, begin, key, tracked, stages)

        renders = set()
        if mirror is not None and pipelined_tracking:
            slots = asyncio.Semaphore(2)
            ordered = asyncio.Queue(maxsize=2)

            async def render_ahead():
                loop = asyncio.get_running_loop()
                while True:
                    await slots.acquire()
                    frame, begin, gray, native = await prepare_frame()
                    job = mirror.prepare_render(frame[:2][::-1], frame[5]) if frame[6] is not None else None
                    task = None
                    if job is not None:
                        task = loop.run_in_executor(app.state.render_executor, partial(
                            mirror.render_frame, job, frame[4], frame[6], frame[5],
                            gray=gray, compact=True, native=native, frame_size=frame[:2]))
                        renders.add(task)
                    ordered.put_nowait((frame, begin, job, task))

            async def send_in_order():
                while True:
                    frame, begin, job, task = await ordered.get()
                    tracked = stages = None
                    if task is not None:
                        patch, elapsed, stages = await asyncio.shield(task)
                        tracked = (patch, elapsed)
                        renders.remove(task)
                    await send_frame(frame, begin, job.key if job is not None else None, tracked, stages)
                    slots.release()

            tasks = [asyncio.create_task(coro()) for coro in (receive, render_ahead, send_in_order)]
        else:
            tasks = [asyncio.create_task(coro()) for coro in (receive, reply)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except WebSocketDisconnect:
            pass
        finally:
            if traced:
                trace_progress["socket_lifetime_ms"] = (perf_counter()-opened_at)*1000
            if mirror is not None:
                mirror.shutdown()
            for task in tasks:
                task.cancel()
            try:
                await asyncio.gather(*tasks, return_exceptions=True)
                if renders:
                    await asyncio.gather(*renders, return_exceptions=True)
            finally:
                if parser is not None:
                    parser.close()

    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--port", type=int, default=8771)
    p.add_argument("--livemirror", action="store_true")
    p.add_argument("--livemirror-standalone", action="store_true")
    p.add_argument("--remote-timeout", type=float)
    p.add_argument("--remote-gpu-url")
    p.add_argument("--fashn-base", type=Path, default=ROOT / ".cache/v4-fashn-weights")
    p.add_argument("--fashn-src", type=Path, default=ROOT / ".cache/fashn-src/src/fashn_vton")
    p.add_argument("--lora", type=Path)
    p.add_argument("--fast-canvas", action="store_true", help="Opt into the smaller FASHN canvas after a quality check")
    p.add_argument("--local-backend", choices=("mps", "mlx"), default="mps")
    p.add_argument("--hybrid-official", action="store_true")
    p.add_argument("--mlx-cache-limit-mib", type=int)
    p.add_argument("--mlx-rope-scale", type=float, choices=(1., 1.5), default=1.)
    p.add_argument("--parser-utility", action="store_true", help="Run periodic native segmentation at utility priority")
    p.add_argument("--fast-tracking", action="store_true", help="Align cached protection and prioritize the newest camera frame")
    p.add_argument("--pipelined-tracking", action="store_true", help="Use two ordered CPU tracking workers with 8-bit layers")
    p.add_argument("--tracking-alpha16", action="store_true", help="Resample optional 16-bit coverage in pipelined tracking")
    p.add_argument("--experience-v70", action="store_true", help="Native HD capture and V7.0-A clothing motion")
    p.add_argument("--keyframe-process", action="store_true", help="Isolate the single local MLX model in a child process")
    p.add_argument("--mlx-yield-blocks", type=int, choices=(2, 3, 4, 8), default=4)
    p.add_argument("--mlx-yield-sleep-ms", type=float, choices=(1., 2.))
    p.add_argument("--mlx-detector-compute", choices=("cpu2", "cpu4", "ane", "gpu"), default="cpu2")
    p.add_argument("--mlx-layout", action="store_true")
    p.add_argument("--mlx-compile", action="store_true")
    p.add_argument("--mlx-prune-garment", action="store_true")
    p.add_argument("--mlx-int8", action="store_true")
    p.add_argument("--mlx-direct-pose", action="store_true")
    p.add_argument("--mlx-coreml-pose", action="store_true")
    p.add_argument("--mlx-garment-cache", type=Path)
    p.add_argument("--keyframe-steps", type=int, choices=(3, 4))
    p.add_argument("--prepare-local-on-start", action="store_true")
    p.add_argument("--native-webcam", action="store_true", help="Use the native V5.0 LiveMirror adapter")
    p.add_argument("--agnostic-mode", choices=("v53",))
    p.add_argument("--garment-library", type=Path)
    p.add_argument("--garment-uploads", type=Path, default=Path(".cache/v60/user-garments"))
    p.add_argument("--garment-matting", type=Path)
    p.add_argument("--raft-scale", type=float, choices=(.5, 1.))
    p.add_argument("--synthesis-scale", type=float, choices=(.5, 1.))
    args = p.parse_args()
    if args.pipelined_tracking and (not args.fast_tracking or args.keyframe_process or args.local_backend != "mlx"):
        p.error("--pipelined-tracking requires single-process MLX with --fast-tracking")
    if args.tracking_alpha16 and not args.pipelined_tracking:
        p.error("--tracking-alpha16 requires --pipelined-tracking")
    if args.experience_v70 and not (args.livemirror_standalone and args.pipelined_tracking and args.hybrid_official):
        p.error("--experience-v70 needs standalone pipelined Hybrid Official LiveMirror")
    if args.mlx_cache_limit_mib is not None and args.mlx_cache_limit_mib <= 0:
        p.error("--mlx-cache-limit-mib must be positive")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Disable MPS CPU fallback for this service")
    renderer = None
    if args.livemirror or args.livemirror_standalone:
        from engine.livemirror_engine import KeyframeRenderer
        if args.keyframe_process:
            from engine.local_keyframe_worker import ProcessKeyframeRenderer as KeyframeRenderer
        timeout = args.remote_timeout
        if timeout is None and args.livemirror_standalone:
            timeout = 15.
        version = "v40" if args.livemirror_standalone else "v30"
        adapter = args.lora or ROOT / "artifacts_archive" / version / "checkpoints/fashn_v15_fast_lora.safetensors"
        if args.native_webcam and (not args.livemirror_standalone or args.lora is None):
            p.error("--native-webcam requires standalone mode with the explicit V5.0 --lora path")
        if args.agnostic_mode and (not args.livemirror_standalone or args.lora is None):
            p.error("--agnostic-mode requires standalone mode and an explicit V5.3 --lora")
        canvas = (576, 384) if args.fast_canvas else (864, 576) if args.local_backend == "mlx" else None
        mlx_options = dict(yield_blocks=args.mlx_yield_blocks, layout=args.mlx_layout, compile_ops=args.mlx_compile,
            prune_garment=args.mlx_prune_garment, quantize=args.mlx_int8, direct_pose=args.mlx_direct_pose,
            pose_provider="CoreMLExecutionProvider" if args.mlx_coreml_pose else "CPUExecutionProvider",
            garment_cache_dir=args.mlx_garment_cache, detector_compute=args.mlx_detector_compute,
            yield_sleep_ms=args.mlx_yield_sleep_ms)
        renderer = KeyframeRenderer(base_weights=args.fashn_base, lora=adapter, source=str(args.fashn_src), garment=GARMENT,
                                    remote_url=args.remote_gpu_url, shape=canvas,
                                    device=args.local_backend, steps=args.keyframe_steps, warm_on_start=args.prepare_local_on_start,
                                    anchor_near_top=False, remote_timeout=timeout, native_webcam=args.native_webcam,
                                    agnostic_mode=args.agnostic_mode, hybrid_official=args.hybrid_official,
                                    mlx_cache_limit_mib=args.mlx_cache_limit_mib, mlx_rope_scale=args.mlx_rope_scale,
                                    mlx_options=mlx_options, experience_v70=args.experience_v70)
    weights = None if args.livemirror_standalone else args.weights
    library = None
    if args.garment_library is not None:
        if not args.livemirror_standalone:
            p.error("--garment-library requires standalone LiveMirror mode")
        from engine.garment_library import GarmentLibrary
        from training.garments_v60 import GarmentMatting
        matting = GarmentMatting(args.garment_matting, threads=1 if args.pipelined_tracking else 2) if args.garment_matting else None
        library = GarmentLibrary(args.garment_library, args.garment_uploads, matting=matting)
    uvicorn.run(create_service(weights, keyframe_renderer=renderer, fast_tracking=args.fast_tracking,
                               parser_utility=args.parser_utility, pipelined_tracking=args.pipelined_tracking,
                               tracking_alpha16=args.tracking_alpha16,
                               raft_scale=args.raft_scale, synthesis_scale=args.synthesis_scale,
                               garment_library=library), host="127.0.0.1", port=args.port,
                ws_max_size=MAX_BYTES, ws_max_queue=2, ws_per_message_deflate=False, ws="websockets-sansio")
