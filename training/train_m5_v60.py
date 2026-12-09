"""Run one checkpoint interval of the rank-32 BF16 M5 milestone."""

import argparse
from datetime import datetime, timezone
import json
from math import cos, isfinite, pi
from pathlib import Path
from random import Random
from time import perf_counter

import cv2
import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import AdamW
import numpy as np
import torch

from training.archive import append_record, read_lines, sha256, write_json
from training.bench_smd_v60 import CheckpointedMlxFashn
from training.evaluate_teacher_v60_reference import open_image
from training.fashn_v15 import BASE_SHA256, FAST, NATIVE
from training.label_m5_v60 import CANVAS_FIELDS, MIN_TRAIN_PAIRS
from training.teacher_v51 import project_noise


class AlexPerceptual:
    """MLX differentiable port of the pinned evaluation LPIPS feature slices."""
    def __init__(self, model):
        self.shift, self.scale = (mx.array(x.detach().numpy().transpose(0, 2, 3, 1))
                                  for x in (model.scaling_layer.shift, model.scaling_layer.scale))
        self.blocks = []
        for index, linear in enumerate(model.lins, 1):
            block = []
            for layer in getattr(model.net, f"slice{index}"):
                if isinstance(layer, torch.nn.Conv2d):
                    weight = mx.array(layer.weight.detach().numpy().transpose(0, 2, 3, 1))
                    bias = mx.array(layer.bias.detach().numpy())
                    block.append(("conv", (weight, bias, layer.stride, layer.padding)))
                elif isinstance(layer, torch.nn.ReLU):
                    block.append(("relu", ()))
                elif isinstance(layer, torch.nn.MaxPool2d):
                    block.append(("max_pool", (layer.kernel_size, layer.stride)))
                else:
                    raise TypeError(f"Unsupported LPIPS layer: {type(layer)}")
            coefficient = mx.array(linear.model[-1].weight.detach().numpy().reshape(-1))
            self.blocks.append((block, coefficient))

    def features(self, pixels):
        value = (pixels - self.shift) / self.scale
        result = []
        for layers, _ in self.blocks:
            for kind, parameters in layers:
                if kind == "conv":
                    weight, bias, stride, padding = parameters
                    value = mx.conv2d(value, weight, stride=stride, padding=padding) + bias
                elif kind == "relu":
                    value = mx.maximum(value, 0.)
                else:
                    size, stride = parameters
                    value = nn.MaxPool2d(size, stride=stride)(value)
            norm = mx.sqrt(mx.maximum(mx.sum(mx.square(value), axis=-1, keepdims=True), 1e-20)) + 1e-10
            result.append(value/norm)
        return result

    def distance(self, output, target_features):
        return sum(mx.mean(mx.sum(mx.square(value-target)*weights, axis=-1))
                   for value, target, (_, weights) in zip(self.features(output), target_features, self.blocks, strict=True))


def projected_states(states, times):
    resized = np.stack([cv2.resize(frame.astype(np.float32), FAST[::-1], interpolation=cv2.INTER_AREA) for frame in states])
    high = torch.from_numpy(states[0].astype(np.float32).transpose(2, 0, 1)[None])
    unit_noise = project_noise(high).permute(0, 2, 3, 1).numpy()[0]
    return resized + (1-times[:, None, None, None].astype(np.float32)) * (unit_noise-resized[0])


def examples(folder, step, runtime):
    with np.load(folder / "trajectory.npz", allow_pickle=False) as arrays:
        data = {key: arrays[key] for key in CANVAS_FIELDS}
        times = arrays["student_times"]
        states = arrays["student_states"]
        masks = arrays["masks"]
    if runtime.shape == FAST:
        with np.load(folder / "fast-condition.npz", allow_pickle=False) as arrays:
            data = {key: arrays[key] for key in CANVAS_FIELDS}
        states = projected_states(states, times)
        masks = cv2.resize(masks, FAST[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
    interval = (step-1) % 3
    time = float(times[interval])
    delta = float(times[interval+1]-time)
    start, target = [mx.array(frame[None], dtype=mx.float32) for frame in states[interval:interval+2]]
    condition = runtime.pixels(data["scene"][None])
    pose = runtime.pixels(data["pose"][None])
    cloth = runtime.pixels(np.concatenate((data["garment"], data["garment_pose"]), axis=-1)[None])
    tokens = runtime.patch(cloth, "garment_embedder")
    include = np.zeros(runtime.shape, dtype=np.float32)
    left, top, right, bottom = (int(value) for value in data["padding_ltrb"])
    include[top:runtime.shape[0]-bottom, left:runtime.shape[1]-right] = 1.
    mx.eval(start, target, condition, pose, tokens)
    return {"body": condition, "pose": pose, "tokens": tokens, "time": time, "delta": delta, "image_term": interval == 2,
            "start": start, "target": target, "include": mx.array(include[None, ..., None]), "masks": masks}


def image_objective(batch, metric):
    fabric, print_pixels, erase = (mx.array(batch["masks"][None, ..., c:c+1].astype(np.float32)) for c in range(3))
    target = mx.clip(batch["target"], -1., 1.)
    fabric_np = batch["masks"][..., 0] != 0
    x, y, w, h = cv2.boundingRect(fabric_np.astype(np.uint8))
    if w < 24 or h < 24:
        raise ValueError("Visual approval requires a sufficiently large garment")
    mask = np.where(fabric_np[y:y+h, x:x+w], 1., 0.).astype(np.float32)
    width, height = max(64, w//4), max(64, h//4)
    # Preserve spatial proportions while reducing the feature network's cost.
    ys = np.linspace(y, y+h-1, height).round().astype(np.int32)
    xs = np.linspace(x, x+w-1, width).round().astype(np.int32)
    weight = mx.array(mask[np.ix_(ys-y, xs-x)][None, ..., None])
    row_ids, column_ids = mx.array(ys), mx.array(xs)

    def perceptual_pixels(image):
        return mx.take(mx.take(image, row_ids, axis=1), column_ids, axis=2) * weight

    ref = metric.features(perceptual_pixels(target))
    mx.eval(ref)
    print_weight = 1. + 2.0*print_pixels
    sobel = np.array(((-1., 0., 1.), (-2., 0., 2.), (-1., 0., 1.)), np.float32)/4.
    kernels = [mx.array(np.broadcast_to(matrix[None, ..., None], (3, 3, 3, 1)).copy()) for matrix in (sobel, sobel.T)]

    def objective(prediction):
        difference = mx.clip(prediction, -1., 1.) - target
        absolute = mx.abs(difference)
        textile = mx.sum(absolute*fabric*print_weight)/(3.*mx.sum(fabric*print_weight)+1.)
        erase_l1 = mx.sum(absolute*erase)/(3.*mx.sum(erase)+1.)
        edge = sum(mx.sum(mx.abs(mx.conv2d(difference, kernel, padding=1, groups=3))*fabric*print_weight)
                   for kernel in kernels)/(3.*mx.sum(fabric*print_weight)+1.)
        appearance = metric.distance(perceptual_pixels(mx.clip(prediction, -1., 1.)), ref)
        return .8*textile + .15*erase_l1 + .25*edge + .35*appearance

    return objective


def schedule(update, total):
    if update <= 24:
        return 3e-5*update/24
    return 2e-6+.5*(3e-5-2e-6)*(1+cos(pi*(update-24)/(total-24)))


def checkpoint(output, update, parameters, ema, optimizer, metadata):
    folder = output / f"update-{update:04d}"
    folder.mkdir(exist_ok=True)
    state = {"step": optimizer.step, "learning_rate": optimizer.learning_rate}
    for key in parameters:
        state.update({f"{key}.{moment}": optimizer.state[key][moment] for moment in ("m", "v")})
    for filename, values in (("adapter.safetensors", parameters), ("ema.safetensors", ema), ("adamw.safetensors", state)):
        pending = folder / f"pending-{filename}"
        mx.save_safetensors(str(pending), values, metadata=metadata)
        pending.replace(folder / filename)
    write_json(folder / "checkpoint.json", {"update": update, "metadata": metadata,
        "files": {file: sha256(folder / file) for file in ("adapter.safetensors", "ema.safetensors", "adamw.safetensors")}})


def example_path(labels, row):
    return Path(row.get("source_archive", labels)) / row["name"]


def approved_rows(labels, min_pairs=MIN_TRAIN_PAIRS):
    source = labels / "accepted.jsonl"
    rows = read_lines(source)
    approval = json.loads((labels / "acceptance.json").read_text())
    if (not approval["ready_for_training"] or len(rows) < min_pairs
            or sha256(source) != approval["accepted_manifest_sha256"]):
        raise ValueError(f"Training requires at least {min_pairs} clean, hash-verified pairs")
    for row in rows:
        folder = example_path(labels, row)
        if (row["split"] != "train" or sha256(folder / "teacher.json") != row["teacher_sha256"]
                or any(sha256(folder / name) != row["artifacts"][name] for name in ("trajectory.npz", "fast-condition.npz"))):
            raise ValueError(f"Invalid approved example {row['name']}")
    return rows, approval["accepted_manifest_sha256"]


def supervised_gradients(runtime, parameters, batch, metric, labels):
    truth = (batch["target"] - batch["start"]) / batch["delta"]
    latent = batch["start"].astype(mx.bfloat16)
    image_loss = image_objective(batch, metric) if batch["image_term"] else None

    def objective(adapter):
        runtime.adapters = adapter
        slope = runtime.velocity(latent, batch["time"], batch["body"], batch["pose"], batch["tokens"],
                                 labels, None).astype(mx.float32)
        loss = mx.sum(mx.square(slope-truth)*batch["include"])/(3.*mx.sum(batch["include"])+1.)
        if image_loss is not None:
            loss = loss + image_loss(batch["start"]+batch["delta"]*slope)
        return loss

    try:
        loss, gradients = mx.value_and_grad(objective)(parameters)
    finally:
        runtime.adapters = {}
    norm = mx.sqrt(sum(mx.sum(mx.square(value)) for value in gradients.values()))
    mx.eval(loss, norm)
    value, magnitude = float(loss), float(norm)
    if not isfinite(value) or not isfinite(magnitude) or magnitude <= 0:
        raise FloatingPointError("Non-finite loss or invalid gradient")
    return gradients, norm, value, magnitude, image_loss is not None


def run(args):
    rows, accepted_hash = approved_rows(args.labels, args.min_pairs)
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Unexpected FASHN base model")
    if args.interval < 1 or args.until < args.interval or args.until % args.interval or args.until > args.total:
        raise ValueError("Set --until to the next checkpoint interval")
    import lpips

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    mx.set_cache_limit(args.cache_limit_mib * (1 << 20))
    initial, meta = mx.load(str(args.initial), return_metadata=True)
    if (meta.get("rank"), meta.get("alpha"), meta.get("base_sha256"), meta.get("guidance")) != ("32", "32", BASE_SHA256, "1.0"):
        raise ValueError("Expected a rank-32 CFG-free adapter for the pinned base")
    initial_sha256 = sha256(args.initial)
    meta |= {"milestone_accepted_sha256": accepted_hash, "milestone_initial_sha256": initial_sha256,
             "milestone_total_updates": str(args.total), "milestone_schedule": "teacher_interval_velocity_distillation_v1"}
    if args.fast_only:
        meta |= {"training_canvas": "576x384", "rope_scale": str(args.rope_scale),
                 "training_update_offset": str(args.offset), "training_ema_decay": str(args.ema_decay)}
    args.output.mkdir(parents=True, exist_ok=True)
    absolute = args.offset + args.until
    folder = args.output / f"update-{absolute:04d}"
    folder.mkdir(exist_ok=True)
    if (folder / "checkpoint.json").is_file():
        raise ValueError(f"Training interval {args.until} already completed")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempt_log = folder / f"metrics-{stamp}.jsonl"
    optimizer = AdamW(learning_rate=3e-5, weight_decay=.01, bias_correction=True)
    if args.until == args.interval:
        parameters = {key: value.astype(mx.float32) for key, value in initial.items()}
        ema = dict(parameters)
    else:
        folder = args.output / f"update-{absolute-args.interval:04d}"
        previous = json.loads((folder / "checkpoint.json").read_text())
        if any(previous["metadata"].get(key) != value for key, value in meta.items()):
            raise ValueError("Cannot resume with different data, initializer or schedule")
        if any(sha256(folder / file) != checksum for file, checksum in previous["files"].items()):
            raise ValueError("Checkpoint checksum mismatch")
        parameters = mx.load(str(folder / "adapter.safetensors"))
        ema = mx.load(str(folder / "ema.safetensors"))
        state = mx.load(str(folder / "adamw.safetensors"))
        optimizer.state = {"step": state["step"], "learning_rate": state["learning_rate"],
            **{key: {field: state[f"{key}.{field}"] for field in ("m", "v")} for key in parameters}}
    initial.clear()
    default = open_image(example_path(args.labels, rows[0]) / "garment.png", "RGBA")
    fast = CheckpointedMlxFashn(args.weights, default, str(args.source), FAST, mx.bfloat16, rope_scale=args.rope_scale)
    native = None if args.fast_only else CheckpointedMlxFashn(
        args.weights, default, str(args.source), NATIVE, mx.bfloat16, base_weights=fast.weights)
    metric = AlexPerceptual(lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False))
    labels = mx.array([1], dtype=mx.int32)
    orders = {}
    mx.eval(parameters, ema)
    for step in range(args.until-args.interval+1, args.until+1):
        epoch, position = divmod(step-1, len(rows))
        if epoch not in orders:
            orders[epoch] = Random(6032+epoch).sample(rows, len(rows))
        runtime = native if native is not None and step % 4 == 0 else fast
        start = perf_counter()
        mx.reset_peak_memory()
        attempts = 5 if args.fast_only else 1
        for attempt in range(attempts):
            row = orders[epoch][(position + attempt) % len(rows)]
            try:
                batch = examples(example_path(args.labels, row), step, runtime)
                gradients, norm, value, magnitude, has_image_loss = supervised_gradients(
                    runtime, parameters, batch, metric, labels)
                break
            except (ValueError, OSError, RuntimeError, FloatingPointError) as error:
                if not args.fast_only:
                    raise
                append_record(args.output / "skipped-samples.jsonl", {"update": step + args.offset,
                              "name": row["name"], "error": f"{type(error).__name__}: {error}"})
                mx.clear_cache()
        else:
            raise RuntimeError(f"No usable gradient for update {step+args.offset} after {attempts} samples")
        learning_rate = schedule(step, args.total)
        optimizer.learning_rate = learning_rate
        scale = mx.minimum(1., 1./(norm+1e-6))
        parameters = optimizer.apply_gradients({key: value*scale for key, value in gradients.items()}, parameters)
        ema = {key: ema[key] + (1. - args.ema_decay)*(parameters[key]-ema[key]) for key in parameters}
        mx.eval(parameters, optimizer.state, ema)
        elapsed = perf_counter()-start
        append_record(attempt_log, {"update": step + args.offset, "shape_hw": runtime.shape, "category": row["garment_category"],
            "name": row["name"], "learning_rate": learning_rate, "loss": value, "gradient_norm": magnitude,
            "update_seconds": elapsed, "image_loss_active": has_image_loss, "peak_bytes": mx.get_peak_memory()})
        print(f"{step+args.offset}/{args.total+args.offset} {runtime.shape} {value:.5f} {elapsed:.1f}s", flush=True)
        if step % args.clear_every == 0:
            mx.clear_cache()
    checkpoint(args.output, absolute, parameters, ema, optimizer, {**meta, "milestone_update": str(absolute)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--labels", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--until", type=int, required=True)
    cli.add_argument("--total", type=int, default=400, choices=(400, 500, 600, 800))
    cli.add_argument("--fast-only", action="store_true")
    cli.add_argument("--rope-scale", type=float, default=1., choices=(1., 1.5))
    cli.add_argument("--interval", type=int, default=100)
    cli.add_argument("--offset", type=int, default=0)
    cli.add_argument("--min-pairs", type=int, default=MIN_TRAIN_PAIRS)
    cli.add_argument("--ema-decay", type=float, default=.98)
    cli.add_argument("--cache-limit-mib", type=int, default=768)
    cli.add_argument("--clear-every", type=int, default=4)
    for name, path in {"weights": ".cache/v4-fashn-weights", "source": ".cache/fashn-src/src/fashn_vton",
                       "initial": "artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors"}.items():
        cli.add_argument(f"--{name}", type=Path, default=Path(path))
    run(cli.parse_args())
