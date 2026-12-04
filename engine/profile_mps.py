"""Measure architecture or deployed checkpoint latency on the Apple MPS device."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from engine.realtime_server import RealtimeEngine, StreamState, WEIGHTS
from training.archive import write_json
from training.coordinates import HEIGHT, WIDTH
from training.pf_warp_tryon_model import PFWarpTryOnLite, fuse_student_for_inference

CONFIG = {"flow_base_ch": 32, "gen_base_ch": 48, "flow_divisor": 2, "generator_divisor": 2}


def percentiles(samples):
    return {key: float(np.percentile(samples, pct)) for key, pct in (("p50", 50), ("p95", 95), ("p99", 99))}


@torch.inference_mode()
def architecture_profile():
    torch.manual_seed(42)
    student = PFWarpTryOnLite(**CONFIG).eval()
    fused = fuse_student_for_inference(student)
    original = [torch.rand(1, channels, 96, 64) for channels in (3, 9, 4)]
    error = (student(*original)["output_rgb"] - fused(*original)["output_rgb"]).abs().max().item()
    if error > 1e-5:
        raise RuntimeError(f"Conv-BN fusion drift: {error}")
    metrics = {}
    for format_name, fmt in [("channels_last", torch.channels_last), ("contiguous", torch.contiguous_format)]:
        model = fuse_student_for_inference(student).to(device="mps", dtype=torch.float16, memory_format=fmt)
        tensors = [torch.rand(1, channels, HEIGHT, WIDTH, device="mps", dtype=torch.float16)
                   .contiguous(memory_format=fmt) for channels in (3, 9, 4)]
        cache = model.encode_garment(tensors[2])
        prev_flow = prev_shading = None
        times = []
        for index in range(120):
            torch.mps.synchronize()
            start = perf_counter()
            result = model(*tensors, garment_features=cache, prev_flow=prev_flow,
                           prev_shading=prev_shading, flow_ema_alpha=.65)
            torch.mps.synchronize()
            prev_flow, prev_shading = result["flow"], result["shading"]
            del result
            if index >= 30:
                times.append((perf_counter() - start) * 1000)
        metrics[format_name] = {"model_ms": percentiles(times), "frames": len(times)}
    return {"mode": "untrained_architecture", "config": CONFIG, "fusion_max_error_fp32": error, "layouts": metrics}


def weights_profile(weights, poses):
    engine = RealtimeEngine(weights)
    image, points = poses["rgba"], poses["landmarks"]
    if image.ndim != 4 or len(image) < 90:
        raise ValueError("Need at least 90 aligned consecutive frames")
    state = StreamState()
    for frame, pose in zip(image[:3], points[:3], strict=True):
        engine.infer(frame, pose, state)
    state = StreamState()
    model_ms, server_ms = [], []
    for frame, pose in zip(image[:90], points[:90], strict=True):
        _, model, total = engine.infer(frame, pose, state)
        model_ms.append(model)
        server_ms.append(total)
    return {"mode": "trained_student", "frames": len(model_ms), "config": engine.config,
            "model_ms": percentiles(model_ms), "server_ms": percentiles(server_ms)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    metrics = weights_profile(args.weights, np.load(args.clip)) if args.clip else architecture_profile()
    metrics.update({"device": "mps", "dtype": "float16", "torch": str(torch.__version__), "size": [WIDTH, HEIGHT]})
    write_json(args.output, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
