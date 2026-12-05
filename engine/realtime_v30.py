"""Full-frame V3 loopback service for FP16 MPS and binary RGB/RGBA frames."""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import os
from pathlib import Path
import struct
from time import perf_counter

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import uvicorn

from engine.realtime_server import GARMENT, ROOT, StreamState
from training.coordinates import POSE_FLOATS, canonical_garment, canonical_garment_anchors
from training.pf_warp_tryon_model import fuse_student_for_inference
from training.pf_warp_tryon_v30 import PFWarpTryOnV30
from training.pose_and_losses import compute_uv_prior_v30, pose_geometry_v30, rasterize_pose_10ch_torch

PROTO = "pfwarp-v30"
MAGIC = b"VTON"
VERSION = 3
SHAPES = {(576, 320), (384, 576)}  # (width, height) on the wire
REQUEST = struct.Struct("<4sBBHH2xId")
RESPONSE = struct.Struct("<4sBBHH2xIdff")
PIXELS = REQUEST.size + 4 * POSE_FLOATS
MAX_BYTES = PIXELS + max(w * h * 3 for w, h in SHAPES)
WEIGHTS = ROOT / "artifacts_archive/v30/checkpoints/student_v30_fused_fp16.safetensors"
ORIGINS = {"http://127.0.0.1:8768", "http://localhost:8768", "http://127.0.0.1:8770"}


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


class RealtimeEngineV30:
    def __init__(self, weights=WEIGHTS, compile_geometry=True):
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        with safe_open(weights, framework="pt") as file:
            if (file.metadata() or {}).get("architecture") != "PFWarpTryOnV30":
                raise ValueError("Checkpoint was not exported by the V3.0 trainer")
        net = fuse_student_for_inference(PFWarpTryOnV30().eval())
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
            for _ in range(5):
                self.infer(image, points, stream)
            torch.mps.synchronize()

    @staticmethod
    def tensor(rgb):
        return (torch.from_numpy(rgb).permute(2, 0, 1)[None]
                .to(device="mps", dtype=torch.float16, memory_format=torch.channels_last)
                .mul_(1 / 255))

    @torch.inference_mode()
    def predict(self, rgb, points, stream, alpha, *, compose=False):
        image = self.tensor(rgb)
        landmarks = torch.from_numpy(points)[None]
        coords = landmarks.to("mps")
        h, w = rgb.shape[:2]
        # Keep the 33-point reduction separate from the compiled dense kernels.
        # Inductor's MPS scheduler cannot combine these data-dependent branches.
        geometry = tuple(field.to("mps") for field in pose_geometry_v30(landmarks, h, w))
        terms = self.raster(coords, geometry, h, w), self.grid(coords, self.anchors, geometry, h, w, self.coefficients)
        return self.model(image, coords, self.garment, self.anchors, prev_flow=stream.flow,
                          prev_shading=stream.shading, flow_ema_alpha=alpha, compose_output=compose,
                          conditions=terms)

    @torch.inference_mode()
    def infer(self, rgb, points, stream):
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
        outputs = self.predict(rgb, points, stream, alpha)
        self.end.record()
        stream.points, stream.flow, stream.shading = points, outputs["flow"], outputs["shading"]
        patch = torch.cat((outputs["edit_rgb"].clamp(0, 1), outputs["edit_alpha"].clamp(0, 1)), dim=1)
        pixels = patch[0].permute(1, 2, 0).mul(255).round().to(torch.uint8).contiguous().cpu()
        return pixels.numpy().tobytes(), self.start.elapsed_time(self.end), (perf_counter() - begin) * 1000


def decode_request(packet):
    if len(packet) < PIXELS:
        raise ValueError("Incomplete VTON packet")
    magic, version, flags, w, h, frame_id, sent = REQUEST.unpack_from(packet)
    if magic != MAGIC or version != VERSION or flags != 0 or (w, h) not in SHAPES:
        raise ValueError("Invalid VTON frame header")
    if len(packet) != PIXELS + w * h * 3 or not np.isfinite(sent):
        raise ValueError("Invalid VTON frame length or timestamp")
    coords = np.frombuffer(packet, dtype="<f4", count=POSE_FLOATS, offset=REQUEST.size).reshape(33, 4)
    if (not np.isfinite(coords).all() or np.abs(coords).max() > 9
            or (coords[11:13, 3] < .35).any()):
        raise ValueError("Invalid pose conditions")
    pixels = np.frombuffer(packet, dtype=np.uint8, offset=PIXELS).reshape(h, w, 3)
    return w, h, frame_id, sent, pixels.copy(), coords.copy()


def create_service(weights, origins=ORIGINS):
    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = await asyncio.to_thread(RealtimeEngineV30, weights)
        app.state.gpu = asyncio.Lock()
        app.state.times = defaultdict(lambda: deque(maxlen=600))
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"ready": True, "device": "mps", "dtype": "float16", "model_version": "v30",
                "shapes": sorted(SHAPES), "conditioning": app.state.engine.condition_mode}

    @app.get("/metrics")
    async def metrics():
        return {shape: {"count": len(times), "model_ms": dict(zip(("p50", "p95"),
                          np.percentile(np.asarray(times)[:, 0], (50, 95)).tolist()))}
                for shape, times in app.state.times.items() if times}

    @app.websocket("/ws")
    async def live(socket: WebSocket):
        if socket.headers.get("origin") not in origins or PROTO not in socket.scope.get("subprotocols", ()):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=PROTO)
        pending = asyncio.Queue(maxsize=2)
        previous = StreamState()

        async def receive():
            last = 0
            while True:
                packet = await socket.receive_bytes()
                begin = perf_counter()
                try:
                    frame = decode_request(packet)
                except ValueError:
                    await socket.close(code=1007)
                    return
                if frame[2] <= last:
                    await socket.close(code=1008)
                    return
                last = frame[2]
                await pending.put((frame, begin))

        async def reply():
            while True:
                (w, h, frame_id, sent, pixels, points), begin = await pending.get()
                async with app.state.gpu:
                    job = asyncio.create_task(asyncio.to_thread(app.state.engine.infer, pixels, points, previous))
                    try:
                        patch, model_ms, _ = await asyncio.shield(job)
                    except asyncio.CancelledError:
                        await job
                        raise
                server_ms = (perf_counter() - begin) * 1000
                app.state.times[f"{w}x{h}"].append((model_ms, server_ms))
                await socket.send_bytes(RESPONSE.pack(MAGIC, VERSION, 0, w, h, frame_id, sent, model_ms, server_ms) + patch)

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

    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--port", type=int, default=8771)
    args = p.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Disable MPS CPU fallback for this service")
    uvicorn.run(create_service(args.weights), host="127.0.0.1", port=args.port,
                ws_max_size=MAX_BYTES, ws_max_queue=2, ws_per_message_deflate=False)
