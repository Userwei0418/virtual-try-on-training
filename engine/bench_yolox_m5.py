"""Compare the unchanged upstream YOLOX decoder across M5 execution providers."""
import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from engine.fashn_mlx import DETECTOR_COMPUTE, local_pose_detector
from engine.livemirror_engine import half_body_roi
from training.archive import write_json
from training.fashn_v15 import upstream
from training.hybrid_teacher_v60 import HybridConditioner
from training.real_sources_v31 import SemanticParser


def frame_inputs(source):
    root = Path("artifacts_archive/v60/evaluations/hybrid-dev18")
    prep = HybridConditioner(SemanticParser(), None, source)
    resize = prep.transforms.AspectPreserveResize(target_size=(864, 864), mode="fit", backend="pil")
    crops = []
    for index in range(1, 19):
        case = f"dev-{index:02d}"
        folder = root / case
        with Image.open(folder / "wider-source.png") as image:
            rgb = np.array(image.convert("RGB"))
        height, width = rgb.shape[:2]
        points = np.load(folder / "source-pose33.npy", allow_pickle=False)
        x0, y0, x1, y1 = half_body_roi(prep.parser(rgb), points, width, height, preserve_hem=True)
        crop = resize(Image.fromarray(rgb[y0:y1, x0:x1]), allow_upsampling=False)
        crops.append((case, np.asarray(crop)[..., ::-1].copy()))
    return crops


def compare_boxes(expected, actual):
    if expected.shape != actual.shape:
        return {"equal": False, "shape_match": False, "max_coordinate_px": None, "min_iou": 0.}
    if expected.size == 0:
        return {"equal": True, "shape_match": True, "max_coordinate_px": 0., "min_iou": 1.}
    shared = np.maximum(np.minimum(expected[:, 2:], actual[:, 2:]) - np.maximum(expected[:, :2], actual[:, :2]), 0)
    intersection = shared.prod(axis=1)
    union = (expected[:, 2:] - expected[:, :2]).prod(axis=1) + (actual[:, 2:] - actual[:, :2]).prod(axis=1) - intersection
    return {"equal": bool(np.array_equal(expected, actual)), "shape_match": True,
            "max_coordinate_px": float(np.abs(expected - actual).max()),
            "min_iou": float((intersection / np.maximum(union, 1e-8)).min())}


def run(output, scratch):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    weights = ".cache/v4-fashn-weights"
    source = ".cache/fashn-src/src/fashn_vton"
    _, pose, _ = upstream(source)
    detector_module = import_module(pose.DWposeDetector.__module__.rsplit(".", 1)[0] + ".onnxdet")
    crops = frame_inputs(source)
    reference = {}
    results = {}
    for mode in DETECTOR_COMPUTE:
        try:
            runtime = local_pose_detector(pose, weights, detector_compute=mode)
            session = runtime.pose_estimation.session_det
            detector_module.inference_detector(session, crops[0][1])
            rows = []
            for name, crop in crops:
                start = perf_counter()
                boxes = detector_module.inference_detector(session, crop)
                elapsed = (perf_counter() - start) * 1000
                if mode == "cpu2":
                    reference[name] = boxes
                rows.append({"case": name, "ms": elapsed, "boxes": boxes.tolist(), **compare_boxes(reference[name], boxes)})
            providers = session.get_providers()
            result = {"cases": rows, "input_shape": session.get_inputs()[0].shape, "providers": providers,
                      "p50_ms": float(np.percentile([row["ms"] for row in rows], 50)),
                      "p95_ms": float(np.percentile([row["ms"] for row in rows], 95)),
                      "exact_matches": sum(row["equal"] for row in rows),
                      "max_coordinate_px": max((row["max_coordinate_px"] for row in rows if row["shape_match"]), default=None),
                      "min_iou": min(row["min_iou"] for row in rows)}
            del runtime, session
            if mode in ("ane", "gpu"):
                try:
                    runtime = local_pose_detector(pose, weights, detector_compute=mode, detector_profile=scratch / mode)
                    session = runtime.pose_estimation.session_det
                    detector_module.inference_detector(session, crops[1][1])
                    profile = json.loads(Path(session.end_profiling()).read_text())
                    result["kernel_events"] = dict(Counter(event["args"]["provider"] for event in profile
                                                           if event.get("args", {}).get("provider")))
                except Exception as error:
                    result["profiling_error"] = f"{type(error).__name__}: {error}"
                runtime = session = None
        except Exception as error:
            if mode == "cpu2":
                raise
            result = {"error": f"{type(error).__name__}: {error}"}
        results[mode] = result
        write_json(output, results)
        print(mode, {key: value for key, value in result.items() if key != "cases"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.scratch)
