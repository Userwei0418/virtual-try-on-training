"""Loopback-only PF-WarpTryOn-Lite WebSocket inference service."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import struct
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

from training.coordinates import HEIGHT, POSE_FLOATS, WIDTH, border_feather, canonical_garment, canonical_garment_anchors
from training.pf_warp_tryon_model import PFWarpTryOnLite, PFWarpTryOnV20, fuse_student_for_inference
from training.pose_and_losses import camera_conditions, rasterize_pose_9ch

ROOT = Path(__file__).resolve().parents[1]
GARMENT = ROOT / "dist/assets/field-tee-photo.png"
WEIGHTS = ROOT / "artifacts_archive/v20/checkpoints/pf_warptryon_v20_m5_fp16.safetensors"
REQUEST = struct.Struct("<Id")
RESPONSE = struct.Struct("<Idff")
FRAME_BYTES = WIDTH * HEIGHT * 4
ORIGINS = {"http://127.0.0.1:8768", "http://localhost:8768"}


class RealtimeEngine:
    def __init__(self, weights=WEIGHTS):
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        with safe_open(weights, framework="pt") as file:
            metadata = file.metadata()
        architectures = {"pfwarp-fused-v1": PFWarpTryOnLite, "pfwarp-fused-v20": PFWarpTryOnV20}
        architecture = architectures.get((metadata or {}).get("format"))
        if architecture is None:
            raise ValueError("Invalid fused student checkpoint")
        self.is_v20 = architecture is PFWarpTryOnV20
        self.config = json.loads(metadata["model_config"])
        self.format = torch.channels_last if metadata.get("layout") == "channels_last" else torch.contiguous_format
        model = fuse_student_for_inference(architecture(**self.config).eval())
        model.load_state_dict(load_file(weights), strict=True)
        self.model = model.to(device="mps", dtype=torch.float16, memory_format=self.format)
        self.model_start = torch.mps.Event(enable_timing=True)
        self.model_end = torch.mps.Event(enable_timing=True)
        with Image.open(GARMENT) as photo:
            canonical = canonical_garment(photo)
        self.garment = self.tensor(np.array(canonical, copy=True))
        self.anchors = torch.from_numpy(canonical_garment_anchors(canonical)).to("mps") if self.is_v20 else None
        self.condition = None
        self.condition_mode = None
        self.feather = torch.from_numpy(border_feather(HEIGHT, WIDTH)).to("mps", torch.float16)
        with torch.inference_mode():
            self.garment_features = None if self.is_v20 else self.model.encode_garment(self.garment)
            if self.is_v20:
                self.condition = torch.compile(camera_conditions, fullgraph=True, dynamic=False)
                try:
                    self.warmup()
                    self.condition_mode = "mps_inductor"
                except (torch._dynamo.exc.TorchDynamoException, RuntimeError) as error:
                    self.condition = camera_conditions
                    self.warmup()
                    self.condition_mode = f"mps_eager ({type(error).__name__})"

    def warmup(self):
        rgba = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
        points = np.zeros((33, 4), dtype=np.float32)
        points[0] = (.50, .23, 0, .95)
        points[11] = (.68, .41, 0, .95)
        points[12] = (.32, .41, 0, .95)
        points[13] = (.77, .62, -.02, .90)
        points[14] = (.25, .62, -.02, .90)
        points[15] = (.84, .82, -.04, .85)
        points[16] = (.19, .82, -.04, .85)
        state = StreamState()
        for _ in range(5):
            self.infer(rgba, points, state)
        torch.mps.synchronize()

    def tensor(self, array):
        return (torch.from_numpy(array).permute(2, 0, 1)[None]
                .to(device="mps", dtype=torch.float16, memory_format=self.format)
                .mul_(1 / 255))

    @torch.inference_mode()
    def infer(self, rgba, points, stream, raster=None, begin=None):
        begin = perf_counter() if begin is None else begin
        rgb = self.tensor(np.ascontiguousarray(rgba[:, :, :3]))
        alpha = 1.0
        if stream.points is not None:
            indices = [11, 12, 13, 14, 15, 16, 23, 24]
            displacement = np.linalg.norm(points[indices, :2] - stream.points[indices, :2], axis=1)
            alpha = float(np.clip(np.median(displacement) / .042, .35, .92))
        self.model_start.record()
        out = self.predict(rgb, points, stream, alpha, raster)
        self.model_end.record()
        stream.points = points
        stream.flow, stream.shading = out["flow"], out["shading"]
        roi = ((out["alpha_roi"] - .05) / .95).clamp(0, 1) * self.feather
        patch = torch.cat((out["inner_rgb"].clamp(0, 1), roi), dim=1)
        patch = patch[0].permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu().contiguous()
        return patch.numpy().tobytes(), self.model_start.elapsed_time(self.model_end), (perf_counter() - begin) * 1000


    def predict(self, rgb, points, stream, alpha=1., raster=None):
        options = {"prev_flow": stream.flow, "flow_ema_alpha": alpha,
                   "prev_shading": stream.shading, "compose_output": False}
        if self.is_v20:
            landmarks = torch.from_numpy(points.copy())[None].to("mps")
            terms = self.condition(landmarks, self.anchors, HEIGHT, WIDTH)
            return self.model(rgb, landmarks, self.garment, self.anchors, conditions=terms, **options)
        if raster is None:
            raster = rasterize_pose_9ch(points, HEIGHT, WIDTH)
        pose = torch.from_numpy(raster)[None].to("mps", torch.float16, memory_format=self.format)
        return self.model(rgb, pose, self.garment, garment_features=self.garment_features, **options)


class StreamState:
    def __init__(self):
        self.points = None
        self.flow = None
        self.shading = None


def create_service(weights, origins=ORIGINS):
    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = None
        app.state.error = None
        app.state.times = deque(maxlen=600)
        app.state.lock = asyncio.Lock()
        try:
            app.state.engine = RealtimeEngine(weights)
        except (OSError, RuntimeError, ValueError) as error:
            app.state.error = str(error)
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        engine = app.state.engine
        return {"ready": engine is not None, "device": "mps", "dtype": "float16",
                "error": app.state.error, "size": [WIDTH, HEIGHT],
                "model_config": engine.config if engine else None,
                "model_version": ("v20" if engine.is_v20 else "v11") if engine else None,
                "conditioning": engine.condition_mode if engine else None}

    @app.get("/metrics")
    async def metrics():
        times = np.asarray(list(app.state.times), dtype=np.float32)
        if not times.size:
            return {"count": 0}
        return {"count": len(times), "model_ms": dict(zip(("p50", "p95"), np.percentile(times[:, 0], (50, 95)).tolist())),
                "server_ms": dict(zip(("p50", "p95"), np.percentile(times[:, 1], (50, 95)).tolist()))}

    @app.websocket("/ws")
    async def stream(socket: WebSocket):
        offered = socket.scope.get("subprotocols", [])
        protocol = "pfwarp-v20" if "pfwarp-v20" in offered else None
        engine = app.state.engine
        if (socket.headers.get("origin") not in origins or engine is None
                or (offered and not (protocol and engine.is_v20))):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=protocol)
        state = StreamState()
        offset = REQUEST.size + POSE_FLOATS * 4
        pending = asyncio.Queue(maxsize=1)

        async def receive_frames():
            last_id = -1
            while True:
                packet = await socket.receive_bytes()
                begin = perf_counter()
                if len(packet) != offset + FRAME_BYTES:
                    await socket.close(code=1003)
                    return
                frame_id, sent = REQUEST.unpack_from(packet)
                points = np.frombuffer(packet, dtype="<f4", count=POSE_FLOATS,
                                       offset=REQUEST.size).reshape(33, 4)
                if (frame_id <= last_id or not np.isfinite(points).all()
                        or np.max(np.abs(points)) > 9 or not np.isfinite(sent)):
                    await socket.close(code=1007)
                    return
                frame = np.frombuffer(packet, dtype=np.uint8, offset=offset).reshape(HEIGHT, WIDTH, 4)
                await pending.put((frame_id, sent, frame, points, begin))
                last_id = frame_id

        async def send_results():
            while True:
                frame_id, sent, frame, points, begin = await pending.get()
                async with app.state.lock:
                    work = asyncio.create_task(asyncio.to_thread(
                        app.state.engine.infer, frame, points, state, None, begin))
                    try:
                        patch, model_ms, total_ms = await asyncio.shield(work)
                    except asyncio.CancelledError:
                        await work
                        raise
                app.state.times.append((model_ms, total_ms))
                await socket.send_bytes(RESPONSE.pack(frame_id, sent, model_ms, total_ms) + patch)

        tasks = [asyncio.create_task(receive_frames()), asyncio.create_task(send_results())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except WebSocketDisconnect:
            return
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Disable MPS CPU fallback for this service")
    uvicorn.run(create_service(args.weights), host="127.0.0.1", port=args.port,
                ws_max_size=FRAME_BYTES + 1024, ws_per_message_deflate=False)


if __name__ == "__main__":
    main()
