"""One 200-update interval of the V7.1 dual-resolution MLX trainer."""

import argparse
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
import platform
from random import Random
from statistics import mean
import subprocess
from time import perf_counter

import cv2
import mlx.core as mx
from mlx.optimizers import AdamW
import numpy as np
from PIL import Image
import torch

from training.archive import append_record, read_lines, sha256, write_json
from training.archive_sense_v71 import CANVAS_FILES, load_sample
from training.bench_smd_v60 import CheckpointedMlxFashn
from training.evaluate_u1pro_v71 import read_json
from training.fashn_v15 import BASE_SHA256, FAST, NATIVE, pack_noise
from training.train_m5_v60 import AlexPerceptual, checkpoint, projected_states, schedule
from training.v71_training_data import (DATA_COMMIT, ENDPOINT_RECEIPT, OUTPUT, STAGED, TRAIN_COUNTS, WEIGHTS,
                                        approved_rows, endpoint_record, release_lock)

FAST_INITIAL = Path("artifacts_archive/v60/checkpoints/fashn_v15_fast_lora_m5_576x384.safetensors")
NATIVE_INITIAL = Path("artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors")
INITIAL_HASHES = {
    "fast": "f136a2933590b2c070cea50e6b3f4fd0567665d6a8a3b60a0067319eb6866a29",
    "native": "84c890a8b679a73ea87dd33d5563cca50b7e6b0e240716556ec94e8f10874816",
}
BRANCHES = {"fast": (FAST, 1.5, FAST_INITIAL), "native": (NATIVE, 1., NATIVE_INITIAL)}
SOURCE = Path(".cache/fashn-src/src/fashn_vton")
INTERVAL = 200
MICROBATCH = 2
ACCUMULATION = 2
EFFECTIVE_BATCH = MICROBATCH * ACCUMULATION
EMA_DECAY = .995
RECIPE = "v71-trajectory-plus-masked-endpoint-unroll-1"


def hardware_guard():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("V7.1 training requires an Apple Silicon Mac Studio")
    model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    minimum_gib = 36 if chip == "Apple M5 Max" else 64
    if memory < minimum_gib * (1 << 30):
        raise RuntimeError(f"{model} has {memory / (1 << 30):.0f} GiB; expected {minimum_gib} GiB or more")
    service = subprocess.run(["lsof", "-nP", "-t", "-iTCP:8769", "-sTCP:LISTEN"],
                             capture_output=True, text=True, check=False)
    if service.stdout.strip():
        raise RuntimeError("A LiveMirror backend is listening on this host; use the separate training host")
    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal is unavailable")
    return {"model": model, "chip": chip, "unified_memory_bytes": memory}


def verify_lock(output, release=None):
    if release is not None:
        return release_lock(release)
    latest, _ = approved_rows()
    lock = output / "training-manifest-109.jsonl"
    receipt = read_json(output / "training-data-verified.json")
    rows = read_lines(lock)
    endpoint = endpoint_record(output, rows)
    if (receipt["training_manifest_sha256"] != sha256(lock) or rows != latest
            or receipt.get("endpoint_manifest_sha256") != sha256(output / ENDPOINT_RECEIPT)
            or receipt.get("endpoint_canvas_files") != len(endpoint["files"])
            or receipt["data_commit"] != DATA_COMMIT or receipt["base_fashn_sha256"] != BASE_SHA256
            or receipt["heldout_image_reads"] != 0 or receipt["by_supervision"] != TRAIN_COUNTS
            or receipt["verified_training_members"] <= 0):
        raise ValueError("Run the signed-data hydration and verification before training")
    return rows, {**receipt, "endpoint_file_hashes": endpoint["files"]}


class BatchOrder:
    """Deterministic homogeneous microbatches with the exact dataset blend over a cycle."""
    def __init__(self, rows, microbatch=MICROBATCH, counts=TRAIN_COUNTS):
        self.size = microbatch
        self.pools = {mode: [row for row in rows if row["supervision"] == mode] for mode in TRAIN_COUNTS}
        if {mode: len(pool) for mode, pool in self.pools.items()} != counts:
            raise ValueError("Unexpected V7.1 supervision counts")
        self.modes = [mode for mode, pool in self.pools.items() for _ in pool]
        self.orders = {}

    def order(self, tag, epoch, values):
        key = (tag, epoch)
        if key not in self.orders:
            self.orders[key] = Random(f"v71-{tag}-{epoch}").sample(values, len(values))
        return self.orders[key]

    def microbatch(self, index):
        cycle, position = divmod(index, len(self.modes))
        order = self.order("mode", cycle, self.modes)
        mode = order[position]
        pool = self.pools[mode]
        consumed = (cycle * len(pool) + order[:position].count(mode)) * self.size
        samples = []
        for slot in range(consumed, consumed + self.size):
            epoch, offset = divmod(slot, len(pool))
            shuffled = self.order(mode, epoch, pool)
            sample = shuffled[offset]
            if samples and sample["name"] == samples[-1]["name"]:
                sample = shuffled[(offset + 1) % len(pool)]
            samples.append(sample)
        return mode, samples


class CanvasDataset:
    def __init__(self, root, shape, endpoint_hashes):
        self.root, self.shape, self.endpoint_hashes = root, shape, endpoint_hashes
        self.checked = set()

    def load(self, row):
        mode = row["supervision"]
        folder = self.root / row["member_prefix"]
        if row["name"] not in self.checked:
            if mode == "trajectory":
                names = ("trajectory.npz", "fast-condition.npz") if self.shape == FAST else ("trajectory.npz",)
            else:
                names = ("fast-endpoint.npz",) if self.shape == FAST else ("native-endpoint.npz",)
            for name in names:
                expected = (row["packaged_files"][name] if mode == "trajectory"
                            else self.endpoint_hashes[f"{row['member_prefix']}/{name}"])
                if sha256(folder / name) != expected:
                    raise ValueError(f"Unexpected sample bytes: {row['name']}/{name}")
            self.checked.add(row["name"])
        sample = load_sample(self.root, row, self.shape)
        h, w = self.shape
        expected = {"scene": (h, w, 3), "pose": (h, w, 1), "garment": (h, w, 3), "garment_pose": (h, w, 1)}
        for name, dims in expected.items():
            if sample[name].shape != dims or sample[name].dtype != np.uint8:
                raise ValueError(f"Unexpected {name} canvas for {row['name']}")
        left, top, right, bottom = map(int, sample["padding_ltrb"])
        if min(left, top, right, bottom) < 0 or left+right >= w or top+bottom >= h:
            raise ValueError(f"Invalid content padding in {row['name']}")
        return sample


def edit_masks(masks):
    """Weight printed fabric and garment edges near neckline and sleeves."""
    fabric, print_pixels, erase, valid = np.moveaxis(masks != 0, -1, 0)
    fabric &= valid
    erase &= valid & ~fabric
    print_pixels &= fabric
    x, y, w, h = cv2.boundingRect(fabric.astype(np.uint8))
    if min(w, h) < 24:
        raise ValueError("Endpoint has insufficient visible garment support")
    yy, xx = np.ogrid[:fabric.shape[0], :fabric.shape[1]]
    edge = fabric & ~cv2.erode(fabric.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    neckline = yy < y + .35*h
    sleeves = ((xx < x + .25*w) | (xx >= x + .75*w)) & (yy < y + .65*h)
    weight = fabric.astype(np.float32) + 2.*print_pixels + 1.5*(edge & (neckline | sleeves)) + .8*erase
    return weight, (fabric | erase), (x, y, w, h)


def perceptual_views(rgb, crops):
    result = []
    for image, (rows, cols, mask) in zip(rgb, crops, strict=True):
        pixels = mx.take(mx.take(image, rows, axis=0), cols, axis=1)
        result.append(pixels * mask)
    return mx.stack(result)


def weighted_mean(values, weight):
    numerator = mx.sum(values * weight, axis=(1, 2, 3))
    denominator = mx.sum(weight, axis=(1, 2, 3)) * values.shape[-1]
    return mx.mean(numerator / mx.maximum(denominator, 1.))


def batch_inputs(runtime, dataset, mode, rows, index, accumulation=ACCUMULATION):
    """Prepare one homogeneous batch; frozen garment features are outside autodiff."""
    samples = [dataset.load(row) for row in rows]
    inputs = {field: np.stack([sample[field] for sample in samples]) for field in CANVAS_FILES}
    scene = runtime.pixels(inputs["scene"])
    pose = runtime.pixels(inputs["pose"])
    garment = runtime.pixels(np.concatenate((inputs["garment"], inputs["garment_pose"]), axis=-1))
    conditioned = {"scene": scene, "pose": pose, "tokens": runtime.patch(garment, "garment_embedder"),
                   "labels": mx.ones((len(samples),), dtype=mx.int32)}
    if mode == "trajectory":
        times = samples[0]["student_times"]
        if any(not np.array_equal(sample["student_times"], times) for sample in samples):
            raise ValueError("The pinned teacher schedule changed across the batch")
        slot = (index//accumulation) % 3
        start, target, keep = [], [], []
        for sample in samples:
            states = sample["student_states"]
            if runtime.shape == FAST:
                states = projected_states(states, times)
            start.append(states[slot])
            target.append(states[slot + 1])
            l, t, r, b = sample["padding_ltrb"]
            mask = np.zeros(runtime.shape, np.float32)
            mask[t:runtime.shape[0]-b, l:runtime.shape[1]-r] = 1.
            keep.append(mask)
        start = mx.array(np.stack(start), dtype=mx.float32)
        target = mx.array(np.stack(target), dtype=mx.float32)
        payload = {"start": start, "truth": (target-start)/float(times[slot+1]-times[slot]),
                   "time": float(times[slot]), "weight": mx.array(np.stack(keep)[..., None])}
    else:
        target = mx.array(np.stack([sample["target_rgb"] for sample in samples]), dtype=mx.float32)/127.5-1.
        random = Random(717564 + index)
        seeds = [random.getrandbits(63) for _ in samples]
        noise = mx.array(pack_noise(seeds, runtime.shape, "cpu", torch.float32).permute(0, 2, 3, 1).numpy())
        importance, crops = [], []
        for sample in samples:
            weight, include, (x, y, w, h) = edit_masks(sample["masks"])
            ys = np.linspace(y, y+h-1, 144).round().astype(np.int32)
            xs = np.linspace(x, x+w-1, 144).round().astype(np.int32)
            crops.append((mx.array(ys), mx.array(xs), mx.array(include[np.ix_(ys, xs)][..., None], dtype=mx.float32)))
            importance.append(weight)
        weight = mx.array(np.stack(importance)[..., None])
        target = mx.where(weight > 0, target, scene.astype(mx.float32))
        payload = {"target": target, "noise": noise, "time": random.uniform(.02, .98),
                   "weight": weight, "crops": crops}
    mx.eval(conditioned, payload)
    return conditioned, payload


def gradients(runtime, params, metric, mode, conditioned, payload, unroll_schedule):
    truth = payload["truth"] if mode == "trajectory" else payload["target"]-payload["noise"]
    time = payload["time"]
    start = payload["start"] if mode == "trajectory" else (1-time)*payload["noise"]+time*payload["target"]
    weight = payload["weight"]
    if mode == "endpoint_rgb":
        target_features = metric.features(perceptual_views(payload["target"], payload["crops"]))
        mx.eval(target_features)

    def velocity(value, t):
        return runtime.velocity(value.astype(runtime.dtype), t, conditioned["scene"], conditioned["pose"],
                                conditioned["tokens"], conditioned["labels"], None).astype(mx.float32)

    def objective(adapter):
        runtime.adapters = adapter
        velocity_loss = weighted_mean(mx.square(velocity(start, time)-truth), weight)
        if mode == "trajectory":
            return velocity_loss
        prediction = payload["noise"]
        for now, afterwards in zip(unroll_schedule[:-1], unroll_schedule[1:], strict=True):
            prediction = prediction + (afterwards-now)*velocity(prediction, now)
        prediction = mx.clip(prediction, -1., 1.)
        loss_l1 = weighted_mean(mx.abs(prediction-payload["target"]), weight)
        lpips_loss = metric.distance(perceptual_views(prediction, payload["crops"]), target_features)
        return velocity_loss + loss_l1 + .35 * lpips_loss

    try:
        loss, grad = mx.value_and_grad(objective)(params)
        mx.eval(loss, grad)
    finally:
        runtime.adapters = {}
    if not isfinite(float(loss)):
        raise FloatingPointError(f"Non-finite {mode} loss")
    return float(loss), grad


def parameters_and_optimizer(initial, output, first_update, metadata):
    optimizer = AdamW(learning_rate=3e-5, weight_decay=.01, bias_correction=True)
    if first_update == 1:
        return initial, dict(initial), optimizer
    previous = output / f"update-{first_update-1:04d}"
    receipt = read_json(previous / "checkpoint.json")
    required = {"adapter.safetensors", "ema.safetensors", "adamw.safetensors"}
    if (receipt["update"] != first_update-1 or set(receipt["files"]) != required
            or any(receipt["metadata"].get(key) != value for key, value in metadata.items())
            or any(sha256(previous / name) != digest for name, digest in receipt["files"].items())):
        raise ValueError("Checkpoint metadata or weights do not match the scheduled run")
    params = mx.load(str(previous / "adapter.safetensors"))
    ema = mx.load(str(previous / "ema.safetensors"))
    state = mx.load(str(previous / "adamw.safetensors"))
    if int(state["step"]) != first_update-1 or set(params) != set(ema) or set(params) != set(initial):
        raise ValueError("Incomplete AdamW or LoRA resume state")
    optimizer.state = {"step": state["step"], "learning_rate": state["learning_rate"],
                       **{key: {m: state[f"{key}.{m}"] for m in ("m", "v")} for key in params}}
    return params, ema, optimizer


def optimize(params, ema, optimizer, grad_sum, update, total, accumulation=ACCUMULATION):
    averaged = {name: grad_sum[name]/accumulation for name in params}
    norm = mx.sqrt(sum(mx.sum(mx.square(value)) for value in averaged.values()))
    mx.eval(norm)
    magnitude = float(norm)
    if not isfinite(magnitude) or magnitude <= 0.:
        raise FloatingPointError("Non-finite or empty accumulated gradient")
    scale = mx.minimum(1., 1./(norm+1e-6))
    optimizer.learning_rate = schedule(update, total)
    params = optimizer.apply_gradients({name: value*scale for name, value in averaged.items()}, params)
    ema = {name: ema[name]+(1.-EMA_DECAY)*(params[name]-ema[name]) for name in params}
    mx.eval(params, ema, optimizer.state)
    return params, ema, magnitude


def memory_smoke(args, host, runtime, dataset, rows, initial, metric, stepping):
    """Measure a complete optimizer update in each supervision mode at the proposed batch size."""
    results = {}
    accumulation = EFFECTIVE_BATCH // args.batch_size
    for mode in ("trajectory", "endpoint_rgb"):
        selected = [row for row in rows if row["supervision"] == mode][:args.batch_size]
        params, ema = initial, dict(initial)
        optimizer = AdamW(learning_rate=3e-5, weight_decay=.01, bias_correction=True)
        mx.clear_cache()
        mx.reset_peak_memory()
        began = perf_counter()
        grad_sum = None
        for index in range(accumulation):
            conditions, payload = batch_inputs(runtime, dataset, mode, selected, index, accumulation)
            _, grad = gradients(runtime, params, metric, mode, conditions, payload, stepping)
            grad_sum = grad if grad_sum is None else {name: grad_sum[name]+grad[name] for name in params}
            mx.eval(grad_sum)
            del conditions, payload, grad
        params, ema, norm = optimize(params, ema, optimizer, grad_sum, 1, args.total, accumulation)
        results[mode] = {"peak_mlx_bytes": mx.get_peak_memory(), "seconds": perf_counter()-began, "gradient_norm": norm}
        del params, ema, optimizer, grad_sum
    write_json(args.smoke_report, {**host, "branch": args.branch, "cache_gib": args.cache_gib,
                                 "batch_size": args.batch_size, "gradient_accumulation": accumulation, "modes": results})


def run(args):
    import lpips

    host = hardware_guard()
    if args.smoke_report is None and (args.until is None or args.until % INTERVAL or not INTERVAL <= args.until <= args.total):
        raise ValueError("Set --until to a valid 200-update checkpoint")
    shape, rope_scale, initializer = BRANCHES[args.branch]
    rows, approval = verify_lock(args.output, args.release)
    accumulation = EFFECTIVE_BATCH // args.batch_size
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Unexpected FASHN base checkpoint")
    if sha256(initializer) != INITIAL_HASHES[args.branch]:
        raise ValueError(f"Wrong warm start for {args.branch}")
    output = args.output / args.branch
    if args.smoke_report is None:
        folder = output / f"update-{args.until:04d}"
        if (folder / "checkpoint.json").exists():
            raise ValueError("Checkpoint already exists; evaluate it or select the next interval")
        folder.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    mx.set_cache_limit(args.cache_gib*(1 << 30))
    initial, metadata = mx.load(str(initializer), return_metadata=True)
    if (metadata.get("rank"), metadata.get("alpha"), metadata.get("base_sha256"), metadata.get("guidance")) != (
            "32", "32", BASE_SHA256, "1.0"):
        raise ValueError("Invalid rank-32 initialization")
    metadata |= {"steps": "3", "rope_scale": str(rope_scale), "training_canvas": f"{shape[0]}x{shape[1]}",
                 "v71_recipe": RECIPE, "v71_data_commit": DATA_COMMIT,
                 "v71_manifest_sha256": approval["training_manifest_sha256"],
                 "v71_endpoint_sha256": approval["endpoint_manifest_sha256"],
                 "v71_initializer_sha256": INITIAL_HASHES[args.branch], "v71_total_updates": str(args.total),
                 "v71_effective_batch": str(EFFECTIVE_BATCH), "v71_branch": args.branch}
    with Image.open(args.staged / rows[0]["member_prefix"] / "garment.png") as image:
        garment = image.convert("RGBA")
    runtime = CheckpointedMlxFashn(args.weights, garment, str(args.source), shape, mx.bfloat16, rope_scale=rope_scale)
    stepping = tuple(float(time) for time in runtime.utils.get_rf_schedule(3, mu=1.5))
    metric = AlexPerceptual(lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False))
    dataset = CanvasDataset(args.staged, shape, approval["endpoint_file_hashes"])
    parameters = {key: value.astype(mx.float32) for key, value in initial.items()}
    del initial
    if args.smoke_report is not None:
        return memory_smoke(args, host, runtime, dataset, rows, parameters, metric, stepping)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempt = folder / f"metrics-{stamp}.jsonl"
    first = args.until-INTERVAL+1
    params, ema, optimizer = parameters_and_optimizer(parameters, output, first, metadata)
    del parameters
    sampler = BatchOrder(rows, args.batch_size, approval["by_supervision"])
    mx.eval(params, ema)
    print(f"{host['model']} {host['unified_memory_bytes'] // (1 << 30)} GiB | {args.branch} BF16 | updates {first}–{args.until}", flush=True)
    for update in range(first, args.until+1):
        began = perf_counter()
        mx.reset_peak_memory()
        grad_sum = None
        batches = []
        for index in range((update-1)*accumulation, update*accumulation):
            mode, selected = sampler.microbatch(index)
            conditions, payload = batch_inputs(runtime, dataset, mode, selected, index, accumulation)
            value, grad = gradients(runtime, params, metric, mode, conditions, payload, stepping)
            grad_sum = grad if grad_sum is None else {name: grad_sum[name]+grad[name] for name in params}
            mx.eval(grad_sum)
            batches.append({"kind": mode, "names": [row["name"] for row in selected], "loss": value})
            del conditions, payload, grad
        params, ema, norm = optimize(params, ema, optimizer, grad_sum, update, args.total, accumulation)
        del grad_sum
        record = {"update": update, "loss": mean(batch["loss"] for batch in batches), "microbatches": batches,
                  "seconds": perf_counter()-began, "peak_mlx_bytes": mx.get_peak_memory(), "gradient_norm": norm,
                  "lr": schedule(update, args.total)}
        append_record(attempt, record)
        print(f"{update}/{args.total} loss={record['loss']:.5f} seconds={record['seconds']:.1f} "
              f"peak_mlx_gib={record['peak_mlx_bytes']/(1<<30):.2f}", flush=True)
    checkpoint(output, args.until, params, ema, optimizer, {
        **metadata, "v71_update": str(args.until), "v71_metrics": attempt.name,
    })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--branch", choices=tuple(BRANCHES), required=True)
    cli.add_argument("--total", type=int, choices=(800, 1000, 1200), default=1000)
    cli.add_argument("--until", type=int)
    cli.add_argument("--smoke-report", type=Path)
    cli.add_argument("--release", type=Path)
    cli.add_argument("--batch-size", type=int, choices=(1, 2), default=MICROBATCH)
    cli.add_argument("--cache-gib", type=int, choices=range(6, 17), default=12)
    for arg, path in {"output": OUTPUT, "staged": STAGED, "weights": WEIGHTS, "source": SOURCE}.items():
        cli.add_argument(f"--{arg}", type=Path, default=path)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
