"""CPU preflight with real signed samples and a lightweight differentiable stand-in."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import mlx.core as mx
import numpy as np
import torch

from engine.fashn_mlx import MlxFashn
from training.archive import write_json
from training.eval_studio_v71 import FIXTURES, hydrate, source_metrics, verify_fixtures
from training.train_m5_v60 import AlexPerceptual, checkpoint
from training.train_studio_v71 import (BRANCHES, ACCUMULATION, BatchOrder, CanvasDataset, batch_inputs,
                                       gradients, hardware_guard, optimize, parameters_and_optimizer, verify_lock,
                                       weighted_mean)
from training.v71_training_data import OUTPUT, STAGED


class TraceRuntime:
    """Exercise the actual sample adapter and gradient functions on CPU."""
    dtype = mx.bfloat16
    pixels = MlxFashn.pixels

    def __init__(self, shape):
        self.shape = shape
        self.adapters = {}
        self.calls = []

    def patch(self, garment, name):
        assert name == "garment_embedder" and garment.shape == (2, *self.shape, 4)
        return mx.mean(garment.astype(mx.float32), axis=(1, 2))

    def velocity(self, value, time, scene, pose, tokens, labels, cancelled):
        assert value.shape == scene.shape == (2, *self.shape, 3)
        assert pose.shape == (2, *self.shape, 1) and tokens.shape == (2, 4)
        assert value.dtype == scene.dtype == self.dtype and labels.shape == (2,) and cancelled is None
        self.calls.append(time)
        return value.astype(mx.float32) * self.adapters["toy.down"] + .05*scene.astype(mx.float32)


def check_parity(args):
    import lpips

    mx.set_default_device(mx.cpu)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows, lock = verify_lock(args.output)
    fixture = verify_fixtures(args.fixtures)
    order = BatchOrder(rows)
    actual = {}
    for i in range(len(rows)):
        mode, microbatch = order.microbatch(i)
        assert len(microbatch) == 2 and microbatch[0]["name"] != microbatch[1]["name"]
        actual[mode] = actual.get(mode, 0) + 1
    assert actual == lock["by_supervision"]
    metric = AlexPerceptual(lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False))
    reports = []
    for branch, (shape, rope, _) in BRANCHES.items():
        dataset = CanvasDataset(args.staged, shape, lock["endpoint_file_hashes"])
        runtime = TraceRuntime(shape)
        initial = {"toy.down": mx.array([.11, .17, .13], dtype=mx.float32)}
        meta = {"data": lock["training_manifest_sha256"], "branch": branch}
        inputs = []
        for step, mode in enumerate(("trajectory", "endpoint_rgb")):
            selected = [row for row in rows if row["supervision"] == mode][:2]
            conditions, payload = batch_inputs(runtime, dataset, mode, selected, step)
            schedule = (0., .4, .7, 1.)
            runtime.calls.clear()
            value, diff = gradients(runtime, initial, metric, mode, conditions, payload, schedule)
            assert runtime.calls == ([payload["time"]] if mode == "trajectory" else [payload["time"], *schedule[:-1]])
            assert np.isfinite(np.asarray(diff["toy.down"])).all()
            assert value > 0. and np.any(np.asarray(diff["toy.down"]) != 0.)
            if mode == "endpoint_rgb":
                outside = np.asarray(payload["weight"][..., 0]) == 0
                assert outside.any()
                assert np.array_equal(np.asarray(payload["target"])[outside],
                                      np.asarray(conditions["scene"].astype(mx.float32))[outside])
                ones = mx.ones_like(payload["target"])
                enormous = mx.where(payload["weight"]>0, ones, ones*1e4)
                masked = float(weighted_mean(enormous, payload["weight"]))
                reference = float(weighted_mean(ones, payload["weight"]))
                assert masked == reference and abs(reference-1.) < 5e-4, (masked, reference)
            reports.append({"branch": branch, "shape_hw": shape, "rope_scale": rope, "sample_names": [r["name"] for r in selected],
                            "supervision": mode, "velocity_calls": list(runtime.calls), "loss": value})
            inputs.append(diff)
        grad_sum = {name: sum(distinct[name] for distinct in inputs) for name in initial}
        with TemporaryDirectory(prefix="v71-cpu-checkpoint-") as directory:
            folder = Path(directory)
            p0, e0, opt0 = parameters_and_optimizer(initial, folder, 1, meta)
            p1, e1, _ = optimize(p0, e0, opt0, grad_sum, 1, 1000)
            checkpoint(folder, 1, p1, e1, opt0, meta)
            p1_resumed, e1_resumed, resumed = parameters_and_optimizer(initial, folder, 2, meta)
            p2, e2, _ = optimize(p1, e1, opt0, grad_sum, 2, 1000)
            p2r, e2r, _ = optimize(p1_resumed, e1_resumed, resumed, grad_sum, 2, 1000)
            assert all(np.array_equal(np.asarray(a["toy.down"]), np.asarray(b["toy.down"]))
                       for a, b in ((p2, p2r), (e2, e2r)))
            assert int(resumed.step) == 2
    with TemporaryDirectory(prefix="v71-eval-hydrate-") as directory:
        clone = Path(directory)
        hydrate(clone, args.output)
        assert verify_fixtures(clone) == fixture
    baseline = args.fixtures / "golden/fast"
    original = source_metrics(args.fixtures, baseline, baseline)
    assert len(original) == 18 and no_regressions(original)
    try:
        hardware = hardware_guard()
    except RuntimeError as error:
        hardware = {"training_guard": str(error)}
    write_json(args.report, {"mode": "CPU stand-in gradients with pinned real inputs", "shape_checks": reports,
                "checkpoint_resumes_bit_exact": 2, "trajectory_and_endpoint_microbatches": actual,
                "effective_batch": 2*ACCUMULATION, "fixture_files_verified": len(fixture["files"]),
                "holdout_image_reads": 0, "cpu_eval_self_comparison_cases": len(original),
                "device_preflight": hardware, "real_fashn_training_started": False})
    print(f"Verified {len(reports)} CPU gradient branches, 2 exact resume checks, and {len(fixture['files'])} eval files.", flush=True)


def no_regressions(rows):
    return all(not row["face_regression"] and not row["old_sleeve_regression"] for row in rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    cli.add_argument("--staged", type=Path, default=STAGED)
    cli.add_argument("--fixtures", type=Path, default=FIXTURES)
    cli.add_argument("--report", type=Path, default=OUTPUT / "studio-cpu-preflight.json")
    check_parity(cli.parse_args())
