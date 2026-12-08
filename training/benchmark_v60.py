"""Measure V6.0 serving latency and native Teacher throughput on a CUDA worker."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from training.agnostic_v53 import apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import write_json
from training.distill_fashn_lora import load_lora
from training.evaluate_agnostic_v52 import prepare
from training.fashn_v15 import FAST, NATIVE, FashnV15, pack_noise
from training.hardware import v531_cuda_profile
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import GARMENT, PoseReader
from training.teacher_v30 import restore_pose


def time_cuda(device, work):
    torch.cuda.synchronize(device)
    start = perf_counter()
    result = work()
    torch.cuda.synchronize(device)
    return result, (perf_counter() - start) * 1000


def inputs(runtime, cases):
    noise = pack_noise(range(len(cases)), runtime.shape, runtime.device, runtime.dtype)
    return noise, runtime.tensor([c["pixels"] for c in cases]), runtime.tensor([c["hint"] for c in cases])


def latency(runtime, case, original, alternate):
    samples = []
    args = inputs(runtime, [case])
    original_render = runtime.euler(*args, 3)
    miss, cold = time_cuda(runtime.device, lambda: runtime.set_garment(alternate))
    if miss:
        raise AssertionError("The alternate garment unexpectedly hit the cache on its first selection")
    for _ in range(5):
        result, elapsed = time_cuda(runtime.device, lambda: runtime.euler(*args, 3))
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite three-step FASHN result")
        samples.append(elapsed)
    hit, warm = time_cuda(runtime.device, lambda: runtime.set_garment(original))
    if not hit:
        raise AssertionError("The original garment unexpectedly missed its cache entry")
    difference = float((original_render.float() - result.float()).abs().mean() * 127.5)
    if difference <= 0:
        raise AssertionError("A garment switch did not change the generated frame")
    return {"three_step_ms": samples, "three_step_p50_ms": median(samples),
            "uncached_garment_encode_ms": cold, "cached_garment_switch_ms": warm,
            "same_seed_garment_switch_mean_abs_rgb": difference}


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    hardware = v531_cuda_profile(device)
    parser, detector = SemanticParser(), PoseReader()
    report = {"gpu": hardware, "teacher": {}, "keyframes": {},
              "serving_verified": False, "qualification": "in_progress", "torch": str(torch.__version__),
              "cuda": torch.version.cuda}
    with Image.open(GARMENT) as photo:
        original = photo.convert("RGBA")
    with Image.open(args.garment) as photo:
        alternate = photo.convert("RGBA")
    fixtures = []
    for path in args.inputs:
        with Image.open(path) as photo:
            fixtures.append(np.array(photo.convert("RGB")))
    config = {"source": str(args.source), "pad_mode": "zero"}
    native = FashnV15(args.weights, original, device, NATIVE, **config)
    pose = native.detector.pose_estimation
    providers = [session.get_providers()[0] for session in (pose.session_det, pose.session_pose)]
    if providers != ["CUDAExecutionProvider"] * 2:
        raise RuntimeError(f"Incompatible DWPose providers {providers}")
    report["dwpose_providers"] = providers

    def prep(rgb, runtime):
        return prepare(rgb, parser, lambda pixels: restore_pose(pixels, detector), runtime, args.source,
                       select_roi=visible_roi_v53, make_agnostic=apache2_clothing_agnostic_v53)

    batch = hardware["default_teacher_batch"]
    while True:
        cases, prep_ms = time_cuda(device, lambda: [prep(fixtures[i % len(fixtures)], native) for i in range(batch)])
        noise, person, pose_hint = inputs(native, cases)
        try:
            torch.cuda.reset_peak_memory_stats(device)
            (_, euler_ms) = time_cuda(device, lambda: native.euler(noise, person, pose_hint, 20, 1.5))
            break
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            del noise, person, pose_hint
        torch.cuda.empty_cache()
    minutes = (prep_ms + euler_ms) / 60_000
    report["teacher"] = {"shape": NATIVE, "steps": 20, "guidance": 1.5, "batch": batch,
                         "diffusion_ms_per_batch": euler_ms, "prep_ms_per_batch": prep_ms,
                         "projected_images_per_hour_pre_qc": batch * 60 / minutes,
                         "peak_gib": torch.cuda.max_memory_allocated(device) / (1 << 30)}
    write_json(args.output, report)
    del noise, person, pose_hint
    load_lora(native.core, args.lora, merge=True)
    fast = FashnV15(args.weights, original, device, FAST, core=native.core, detector=native.detector,
                   rope_scale=1.5, **config)
    for runtime in (native, fast):
        rgb = fixtures[0]
        med = latency(runtime, prep(rgb, runtime), original, alternate)
        med["shape"] = runtime.shape
        report["keyframes"][f"{runtime.shape[0]}x{runtime.shape[1]}"] = med
        print(f"V6.0 {runtime.shape} {med['three_step_p50_ms']:.1f} ms; uncached garment {med['uncached_garment_encode_ms']:.2f} ms", flush=True)
        write_json(args.output, report)
    qualifying = [row for row in report["keyframes"].values() if row["three_step_p50_ms"] <= 2500]
    report["serving_verified"] = hardware["gpu_class"] == "L4" and bool(qualifying)
    report["serving_shape"] = qualifying[0]["shape"] if report["serving_verified"] else None
    report["qualification"] = ("measured" if report["serving_verified"] else
                               "l4_optimization_required" if hardware["gpu_class"] == "L4" else "pending_l4_measurement")
    write_json(args.output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("weights", "source", "garment", "lora", "output"):
        p.add_argument(f"--{option}", required=True, type=Path)
    p.add_argument("--inputs", nargs="+", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    run(p.parse_args())
