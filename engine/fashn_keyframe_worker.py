"""Optional GPU endpoint for authenticated FASHN keyframe requests."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import ctypes
from io import BytesIO
from pathlib import Path
import os
import secrets

import cv2
from fastapi import FastAPI, HTTPException, Request, Response
import numpy as np
from PIL import Image
import uvicorn

from engine.realtime_server import GARMENT
from engine.livemirror_engine import AGNOSTIC_MEDIA, KeyframeRenderer, encode_agnostic_keyframe, keyframe_thread_qos


CUDA_PROVIDER = "CUDAExecutionProvider"


def verify_cuda_libraries():
    import onnxruntime as ort
    import torch

    if not torch.cuda.is_available() or CUDA_PROVIDER not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider is unavailable; install the CUDA 12 onnxruntime-gpu wheel")
    ctypes.CDLL("libcudart.so.12", mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL("libcudnn.so.9", mode=ctypes.RTLD_GLOBAL)
    cv2.setNumThreads(1)


def warm_up_keyframe_worker(renderer):
    if renderer.device == "cuda":
        verify_cuda_libraries()
        renderer.prepare()
        pose = renderer.net.detector.pose_estimation
        providers = [session.get_providers()[0] for session in (pose.session_det, pose.session_pose)]
        if providers != [CUDA_PROVIDER, CUDA_PROVIDER]:
            raise RuntimeError(f"DWpose unexpectedly selected {providers}; refusing CPU fallback")
    neutral_frame = np.full((320, 576, 3), 127, dtype=np.uint8)
    renderer.sample(neutral_frame, 0)
    return providers if renderer.device == "cuda" else None


def create_app(renderer, token, garment_library=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.gpu = asyncio.Lock()
        app.state.pose_providers = None
        if renderer.device == "mps":
            asyncio.get_running_loop().set_default_executor(
                ThreadPoolExecutor(max_workers=1, initializer=keyframe_thread_qos))
            await asyncio.to_thread(warm_up_keyframe_worker, renderer)
        elif renderer.device == "cuda":
            app.state.pose_providers = await asyncio.to_thread(warm_up_keyframe_worker, renderer)
        elif renderer.device == "coreml":
            await asyncio.to_thread(renderer.prepare)
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health():
        return {"weights_available": renderer.ready(), "device": renderer.device,
                "lora_sha256": renderer.loaded_lora_sha256, "steps": renderer.settings["steps"] if renderer.net else None,
                "pose_providers": app.state.pose_providers, "agnostic_mode": renderer.agnostic_mode,
                "garment_conditioning": garment_library is not None,
                "transport": "jpeg-92-444+mask" if renderer.agnostic_mode == "v53" else "jpeg-92-444"}

    if garment_library is not None:
        from engine.garment_library import garment_bytes

        @app.post("/garments")
        async def register_garment(request: Request):
            if not secrets.compare_digest(request.headers.get("Authorization", ""), f"Bearer {token}"):
                raise HTTPException(status_code=401, detail="Authentication required")
            identifier = request.headers.get("X-VTON-Garment-ID")
            if identifier is None:
                raise HTTPException(422, "Missing garment ID")
            payload = await garment_bytes(request)
            try:
                garment_id = await asyncio.to_thread(garment_library.upload, payload, prepared=True, expected_id=identifier)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            return Response(status_code=204, headers={"X-VTON-Garment-ID": garment_id})

    @app.post("/keyframe")
    async def keyframe(request: Request):
        if not secrets.compare_digest(request.headers.get("Authorization", ""), f"Bearer {token}"):
            raise HTTPException(status_code=401, detail="Authentication required")
        garment = None
        identifier = request.headers.get("X-VTON-Garment-ID")
        if identifier is not None:
            try:
                if garment_library is None:
                    raise KeyError(identifier)
                garment = (identifier, garment_library.path(identifier))
            except KeyError as error:
                raise HTTPException(404, "Unknown garment ID") from error
        content_type = request.headers.get("content-type")
        formats = {"image/jpeg": "JPEG", "image/png": "PNG"}
        if content_type not in formats:
            raise HTTPException(status_code=415, detail="Expected JPEG or PNG")
        try:
            seed = int(request.headers["X-VTON-Seed"])
            if not 0 <= seed < 2**63:
                raise ValueError(seed)
        except (KeyError, ValueError):
            raise HTTPException(status_code=422, detail="Invalid seed") from None
        anchor = request.headers.get("X-VTON-Top-Anchor", "0")
        align_pose = request.headers.get("X-VTON-Align-Pose", "0")
        if anchor not in ("0", "1") or align_pose not in ("0", "1"):
            raise HTTPException(status_code=422, detail="Invalid canvas or pose anchor")
        parts = bytearray()
        async for chunk in request.stream():
            parts.extend(chunk)
            if len(parts) > 3 << 20:
                raise HTTPException(status_code=413, detail="Keyframe too large")
        try:
            with Image.open(BytesIO(parts), formats=[formats[content_type]]) as header:
                w, h = header.size
        except (OSError, SyntaxError, Image.DecompressionBombError):
            raise HTTPException(status_code=422, detail="Invalid image header") from None
        if not (12 <= w <= 1280 and 12 <= h <= 1280 and w * h <= 1280 * 720):
            raise HTTPException(status_code=422, detail="Invalid frame dimensions")
        decoded = cv2.imdecode(np.frombuffer(parts, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise HTTPException(status_code=422, detail="Could not decode keyframe")
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        if app.state.gpu.locked():
            raise HTTPException(status_code=429, detail="The GPU is generating another keyframe")
        async with app.state.gpu:
            generated = await asyncio.to_thread(renderer.sample, rgb, seed, top_anchored=anchor == "1",
                                                align_pose=align_pose == "1", garment=garment)
        headers = {}
        if renderer.loaded_lora_sha256:
            headers["X-VTON-LoRA-SHA256"] = renderer.loaded_lora_sha256
        if identifier is not None:
            headers["X-VTON-Garment-ID"] = identifier
        if renderer.agnostic_mode == "v53":
            return Response(encode_agnostic_keyframe(*generated), media_type=AGNOSTIC_MEDIA, headers=headers)
        # Preserve PNG only for clients which explicitly request it.
        extension, params = (".jpg", [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                      cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]) if content_type == "image/jpeg" else (".png", [])
        ok, encoded = cv2.imencode(extension, cv2.cvtColor(generated, cv2.COLOR_RGB2BGR), params)
        if not ok:
            raise HTTPException(status_code=500, detail="Could not encode keyframe")
        return Response(encoded.tobytes(), media_type=content_type, headers=headers)

    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fashn-base", type=Path, required=True)
    p.add_argument("--lora", type=Path, required=True)
    p.add_argument("--fashn-src", type=Path)
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--device", choices=("mps", "cuda", "coreml"), default="cuda")
    p.add_argument("--coreml-cache", type=Path, default=Path(".cache/fashn-coreml"))
    p.add_argument("--fast-canvas", action="store_true")
    p.add_argument("--native-webcam", action="store_true", help="Use the native V5.0 adapter and pruned garment grid")
    p.add_argument("--agnostic-mode", choices=("v53",))
    p.add_argument("--garment-library", type=Path)
    p.add_argument("--garment-cache", type=Path, default=Path(".cache/v60/worker-garments"))
    args = p.parse_args()
    token = os.environ.get("VTON_REMOTE_GPU_TOKEN", "")
    if not token:
        raise ValueError("Set VTON_REMOTE_GPU_TOKEN before starting the remote worker")
    if args.device in ("mps", "coreml"):
        import torch
        cv2.setNumThreads(2)
        torch.set_num_threads(2)
        if args.device == "mps":
            os.nice(5)
    renderer = KeyframeRenderer(args.fashn_base, args.lora, str(args.fashn_src) if args.fashn_src else None,
                                GARMENT, shape=(576, 384) if args.fast_canvas else None, device=args.device,
                                coreml_cache=args.coreml_cache, native_webcam=args.native_webcam,
                                agnostic_mode=args.agnostic_mode)
    library = None
    if args.garment_library is not None:
        from engine.garment_library import GarmentLibrary
        library = GarmentLibrary(args.garment_library, args.garment_cache)
    uvicorn.run(create_app(renderer, token, library), host="127.0.0.1", port=args.port)
