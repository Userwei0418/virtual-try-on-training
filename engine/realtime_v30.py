"""Full-frame V3 loopback service for FP16 MPS and binary RGB/RGBA frames."""
from __future__ import annotations

import argparse
import json
import asyncio
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import os
from pathlib import Path
import struct
import sys
from time import perf_counter

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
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
PARSE_SHAPES = {(576, 320): (54, 96), (384, 576): (96, 64)}
MAGIC = b"VTON"
VERSION = 3
SHAPES = {(576, 320), (384, 576)}  # (width, height) on the wire
REQUEST = struct.Struct("<4sBBHH2xId")
RESPONSE = struct.Struct("<4sBBHH2xIdff")
PATCH_BOUNDS = struct.Struct("<4H")
PIXELS = REQUEST.size + 4 * POSE_FLOATS
MAX_BYTES = PIXELS + max(w * h * 3 + 6 * int(np.prod(PARSE_SHAPES[w, h])) for w, h in SHAPES)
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


def decode_request(packet, protocol=PROTO):
    if len(packet) < PIXELS:
        raise ValueError("Incomplete VTON packet")
    magic, version, flags, w, h, frame_id, sent = REQUEST.unpack_from(packet)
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
    return w, h, frame_id, sent, pixels.copy(), coords.copy() if coords is not None else None, parse


def create_service(weights, origins=ORIGINS, keyframe_renderer=None, *, raft_scale=None, synthesis_scale=None):
    standalone = weights is None
    if standalone and keyframe_renderer is None:
        raise ValueError("Standalone LiveMirror needs FASHN weights or a keyframe worker")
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
        if keyframe_renderer:
            keyframe_renderer.start()
        try:
            yield
        finally:
            if keyframe_renderer:
                keyframe_renderer.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        engine = app.state.engine
        live_version = "v50" if getattr(keyframe_renderer, "native_webcam", False) else "v43"
        if getattr(keyframe_renderer, "agnostic_mode", None) == "v53":
            live_version = "v53"
        return {"ready": True, "device": "mps", "dtype": "float16",
                "model_version": live_version if standalone else ("v31" if engine.semantic else "v30"),
                "shapes": sorted(SHAPES), "conditioning": "semantic" if standalone else engine.condition_mode,
                "pretrained_feature_scales": None if standalone else engine.scales,
                "student_sha256": None if standalone else engine.weights_sha256,
                "lora_sha256": getattr(keyframe_renderer, "loaded_lora_sha256", None),
                "keyframe_backend": getattr(keyframe_renderer, "last_backend", None),
                "remote_keyframes_configured": bool(getattr(keyframe_renderer, "remote_url", None)),
                "live_mirror": keyframe_renderer.ready() if keyframe_renderer else False}

    @app.get("/metrics")
    async def metrics():
        report = {shape: {"count": len(times), "model_ms": dict(zip(("p50", "p95"),
                          np.percentile(np.asarray(times)[:, 0], (50, 95)).tolist()))}
                for shape, times in app.state.times.items() if times}
        if keyframe_renderer:
            keyframes = app.state.keyframes
            report["fashn_keyframes"] = {"count": len(keyframes),
                                         "latest_ms": keyframes[-1][1] if keyframes else None,
                                         "seconds_since_last": perf_counter() - keyframes[-1][2] if keyframes else None}
        return report

    @app.websocket("/ws")
    async def live(socket: WebSocket):
        engine = app.state.engine
        semantic = standalone or engine.semantic
        if standalone:
            allowed = (LIVEMIRROR_PROTO,)
        elif semantic:
            allowed = (V31_PROTO, LIVEMIRROR_PROTO) if keyframe_renderer else (V31_PROTO,)
        else:
            allowed = (PROTO,)
        protocol = next((tag for tag in socket.scope.get("subprotocols", ()) if tag in allowed), None)
        if socket.headers.get("origin") not in origins or protocol is None:
            await socket.close(code=1008)
            return
        if protocol == LIVEMIRROR_PROTO:
            import secrets
            from engine.livemirror_engine import LiveMirror, small_gray
            mirror = LiveMirror(keyframe_renderer, secrets.randbits(62))
        else:
            mirror = None
        if semantic:
            from engine.livemirror_engine import NativeParseSession, semantic_pose
            parser = NativeParseSession(app.state.native_parser)
        else:
            parser = None
        await socket.accept(subprotocol=protocol)
        pending = asyncio.Queue(maxsize=2)
        previous = StreamState()

        async def receive():
            last = 0
            while True:
                packet = await socket.receive_bytes()
                begin = perf_counter()
                try:
                    frame = decode_request(packet, protocol)
                except ValueError:
                    await socket.close(code=1007)
                    return
                if frame[2] <= last:
                    await socket.close(code=1008)
                    return
                last = frame[2]
                await pending.put((frame, begin))

        async def reply():
            recorded_key = None
            while True:
                (w, h, frame_id, sent, pixels, points, parse), begin = await pending.get()
                tracked = None
                if parser is not None and parse is None:
                    parse = parser.submit(pixels)
                if points is None and parse is not None:
                    points = semantic_pose(parse)
                if mirror is not None and parse is not None:
                    gray = small_gray(pixels)
                    mirror.submit(pixels, parse, points, frame_id, gray=gray)
                    if mirror.current is not None:
                        tracked = await asyncio.to_thread(mirror.render, pixels, parse, points, gray=gray, compact=True)
                if tracked is not None:
                    (layer, x, y), model_ms = tracked
                    patch = bounded_patch_payload(layer, w, h, x, y)
                    method = 1 if mirror.current.generated else 2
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
                if (mirror is not None and mirror.current is not None and mirror.current.generated
                        and mirror.current.sequence != recorded_key):
                    recorded_key = mirror.current.sequence
                    app.state.keyframes.append((recorded_key, mirror.current.elapsed_ms, mirror.current.ready_at))
                version = 4 if semantic else VERSION
                await socket.send_bytes(RESPONSE.pack(MAGIC, version, method, w, h, frame_id, sent, model_ms, server_ms) + patch)

        tasks = [asyncio.create_task(coro()) for coro in (receive, reply)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except WebSocketDisconnect:
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if mirror is not None:
                await mirror.shutdown()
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
    p.add_argument("--native-webcam", action="store_true", help="Use the native V5.0 LiveMirror adapter")
    p.add_argument("--agnostic-mode", choices=("v53",))
    p.add_argument("--raft-scale", type=float, choices=(.5, 1.))
    p.add_argument("--synthesis-scale", type=float, choices=(.5, 1.))
    args = p.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Disable MPS CPU fallback for this service")
    renderer = None
    if args.livemirror or args.livemirror_standalone:
        from engine.livemirror_engine import KeyframeRenderer
        timeout = args.remote_timeout
        if timeout is None and args.livemirror_standalone:
            timeout = 15.
        version = "v40" if args.livemirror_standalone else "v30"
        adapter = args.lora or ROOT / "artifacts_archive" / version / "checkpoints/fashn_v15_fast_lora.safetensors"
        if args.native_webcam and (not args.livemirror_standalone or args.lora is None):
            p.error("--native-webcam requires standalone mode with the explicit V5.0 --lora path")
        if args.agnostic_mode and (not args.livemirror_standalone or args.lora is None):
            p.error("--agnostic-mode requires standalone mode and an explicit V5.3 --lora")
        renderer = KeyframeRenderer(args.fashn_base, adapter, str(args.fashn_src), GARMENT,
                                    remote_url=args.remote_gpu_url, shape=(576, 384) if args.fast_canvas else None,
                                    anchor_near_top=False, remote_timeout=timeout, native_webcam=args.native_webcam,
                                    agnostic_mode=args.agnostic_mode)
    weights = None if args.livemirror_standalone else args.weights
    uvicorn.run(create_service(weights, keyframe_renderer=renderer,
                               raft_scale=args.raft_scale, synthesis_scale=args.synthesis_scale), host="127.0.0.1", port=args.port,
                ws_max_size=MAX_BYTES, ws_max_queue=2, ws_per_message_deflate=False, ws="websockets-sansio")
