"""Compare unrolled reconstruction and on-policy velocity supervision on Apple MPS."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
from math import isfinite
from pathlib import Path
import resource
from types import SimpleNamespace
from threading import Event, Thread
from time import perf_counter

import lpips
import mlx.core as mx
import mlx.optimizers as mlx_optim
import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from engine.fashn_mlx import MlxFashn
from training.archive import sha256, write_json
from training.distill_fashn_lora import LoRALinear, adapter_state, load_lora
from training.distill_fashn_v50 import schedule_time, unroll
from training.distill_fashn_v53 import image_loss
from training.evaluate_teacher_v60_reference import open_image
from training.fashn_v15 import BASE_SHA256, FAST, FashnV15, NATIVE
from training.teacher_v51 import project_noise


class MemoryProbe:
    def __enter__(self):
        self.stop = Event()
        self.baseline = self.get()
        self.peak = self.baseline.copy()
        self.thread = Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    @staticmethod
    def get():
        return {"mps_live_bytes": torch.mps.current_allocated_memory(),
                "mps_driver_bytes": torch.mps.driver_allocated_memory(),
                "process_rss_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

    def watch(self):
        while not self.stop.wait(.1):
            for key, value in self.get().items():
                self.peak[key] = max(value, self.peak[key])

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        for key, value in self.get().items():
            self.peak[key] = max(value, self.peak[key])


def training_attention(q, k, v):
    # Keep the temporary attention allocation bounded without waiting on
    # Metal inside a checkpoint recomputation on the autograd thread.
    if q.shape[-2] <= 768:
        return F.scaled_dot_product_attention(q, k, v)
    return torch.cat([F.scaled_dot_product_attention(block.contiguous(), k, v)
                      for block in q.split(768, dim=-2)], dim=-2)


def example(folder, runtime):
    fields = ("scene", "pose", "garment", "garment_pose", "padding_ltrb")
    with np.load(folder / "training-example.npz", allow_pickle=False) as native:
        batch = {key: native[key] for key in (*fields, "noise", "target", "masks")}
    cv = batch
    if runtime.shape == FAST:
        with np.load(folder / "fast-condition.npz", allow_pickle=False) as fast:
            cv = {key: fast[key] for key in fields}

    def reduce(value, mode):
        return F.interpolate(value, FAST, mode=mode) if runtime.shape == FAST else value

    left, top, right, bottom = cv["padding_ltrb"]
    height, width = runtime.shape
    region = np.s_[..., top:height-bottom, left:width-right]
    noise = torch.from_numpy(batch["noise"]).float().unsqueeze(0)
    if runtime.shape == FAST:
        noise = project_noise(noise)
    condition = runtime.tensor([cv["scene"]])
    pose = runtime.tensor([cv["pose"]])
    # The 3:2 area projection uses a non-divisible MPS adaptive pooling size.
    target = reduce(torch.from_numpy(batch["target"])[None].float(), "area").clamp(-1, 1).to(runtime.device)
    masks = reduce(torch.from_numpy(batch["masks"]).permute(2, 0, 1)[None].float(), "nearest").to(runtime.device)
    garment = runtime.tensor([np.concatenate((cv["garment"], cv["garment_pose"]), -1)])
    with torch.no_grad():
        runtime.garment_tokens = runtime.modules.prepare(runtime.core.garment_embedder(garment))[0]
    return {"condition": condition, "pose": pose, "noise": noise.to(runtime.device, runtime.dtype),
            "target": target, "masks": masks, "region": region}


@contextmanager
def base_projections(layers):
    previous = {name: layer.forward for name, layer in layers.items()}
    try:
        for layer in layers.values():
            layer.forward = layer.base.forward
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = previous[name]


def loss_for(runtime, batch, metric, step, mode, layers):
    import random

    condition, pose, noise, target = (batch[key] for key in ("condition", "pose", "noise", "target"))
    region = batch["region"]
    progress = schedule_time(runtime, step, 0, random.Random(6160 + step))
    latent = torch.lerp(noise.float(), target, progress[:, None, None, None]).to(runtime.dtype)
    slope = runtime.velocity(latent, progress.to(runtime.dtype), condition, pose).float()
    velocity_loss = F.mse_loss(slope, target-noise.float())
    if mode == "velocity":
        return velocity_loss, None
    student_states = []

    def observe(index, now, next_time, state, slope):
        if index == step % 3:
            student_states.append((now, next_time, state.detach(), slope))

    prediction = unroll(runtime, noise, condition, pose, 3, observe=observe if mode == "smd" else None)
    base = velocity_loss + image_loss(prediction[region], target[region], batch["masks"][region], metric)
    if mode != "smd":
        return base, None
    now, next_time, state, student_velocity = student_states[0]
    midpoint = .5*(now+next_time)
    time = torch.full((1,), midpoint, dtype=runtime.dtype, device=runtime.device)
    with torch.no_grad(), base_projections(layers):
        intermediate = state + (midpoint-now)*student_velocity.detach()
        conditional, unconditional = runtime.velocity(intermediate, time, condition, pose, cfg=True)
        teacher_velocity = unconditional.float() + 1.5*(conditional.float()-unconditional.float())
    guided = F.mse_loss(student_velocity[region].float(), teacher_velocity[region])
    return base + .35*guided, {"loss": guided, "student_interval": (now, next_time), "teacher_query_time": midpoint}


def approved_sources(args):
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Unexpected FASHN checkpoint")
    approval = json.loads((args.examples / "gate-summary.json").read_text())
    if not set(args.train_cases).issubset(approval["micro_training_cases"]):
        raise ValueError("Use only the visually approved training cases for this micro-benchmark")
    sources = [args.examples / name for name in args.train_cases]
    for path in sources:
        meta = json.loads((path / "inputs.json").read_text())
        evidence = json.loads((path / "teacher.json").read_text())
        if meta["split"] != "train" or not evidence["eligible_for_training"] or not (path / "training-example.npz").is_file():
            raise ValueError(f"Expected a reviewed training example, got {path}")
    return sources


class CheckpointedMlxFashn(MlxFashn):
    def __init__(self, weights, garment, source, shape, dtype, *, base_weights=None, rope_scale=1.):
        super().__init__(weights, garment, source, load_pose_detector=False, shape=shape, dtype=dtype,
                         base_weights=base_weights, rope_scale=rope_scale)
        self.adapters = {}
        self.blocks = {}

    def adapted_linear(self, adapters, value, name):
        base = self.linear(value, name)
        down = adapters.get(name + ".down")
        if down is None:
            return base
        up = adapters[name + ".up"].astype(value.dtype)
        return base + (value @ down.astype(value.dtype).T) @ up.T

    def checkpointed(self, name, block, *inputs):
        subset = {key: value for key, value in self.adapters.items() if key.startswith(name + ".")}
        if name not in self.blocks:
            def apply(parameters, *tensors):
                return block(*tensors, name, linear=partial(self.adapted_linear, parameters))

            self.blocks[name] = mx.checkpoint(apply)
        return self.blocks[name](subset, *inputs)

    def single(self, src, context, rope, name):
        return self.checkpointed(name, super().single, src, context, rope)

    def double(self, image, cloth, context, name):
        return self.checkpointed(name, super().double, image, cloth, context)


def mlx_velocity_update(args, source):
    from random import Random

    if args.loss != "velocity" or args.updates != 1 or args.shape == "alternating":
        raise ValueError("Select one shape for the MLX velocity update probe")
    shape = NATIVE if args.shape == "native" else FAST
    initial = open_image(source / "garment.png", "RGBA")
    runtime = CheckpointedMlxFashn(args.weights, initial, str(args.source), shape, getattr(mx, args.dtype))
    adapters, meta = mx.load(str(args.initial), return_metadata=True)
    if meta["base_sha256"] != BASE_SHA256 or meta["rank"] != "32" or meta["alpha"] != "32":
        raise ValueError("Expected the pinned rank-32 initialization")
    field_names = ("scene", "pose", "garment", "garment_pose")
    with np.load(source / "training-example.npz", allow_pickle=False) as batch:
        fields = {key: batch[key] for key in field_names}
        target_tensor = torch.from_numpy(batch["target"])[None].float()
        noise_tensor = torch.from_numpy(batch["noise"])[None].float()
    if shape == FAST:
        with np.load(source / "fast-condition.npz", allow_pickle=False) as batch:
            fields = {key: batch[key] for key in field_names}
        target_tensor = F.interpolate(target_tensor, FAST, mode="area")
        noise_tensor = project_noise(noise_tensor)
    condition = runtime.pixels(fields["scene"][None])
    pose = runtime.pixels(fields["pose"][None])
    garment_pose = np.concatenate((fields["garment"], fields["garment_pose"]), -1)
    cloth = runtime.patch(runtime.pixels(garment_pose[None]), "garment_embedder")
    target = mx.clip(mx.array(target_tensor.permute(0, 2, 3, 1).numpy()), -1, 1)
    noise = mx.array(noise_tensor.permute(0, 2, 3, 1).numpy(), dtype=runtime.dtype).astype(mx.float32)
    progress = float(schedule_time(SimpleNamespace(device="cpu"), 0, 0, Random(6160)))
    latent = ((1-progress)*noise + progress*target).astype(runtime.dtype)
    truth = target-noise
    labels = mx.array([1], dtype=mx.int32)

    def loss(parameters):
        runtime.adapters = parameters
        slope = runtime.velocity(latent, progress, condition, pose, cloth, labels, None).astype(mx.float32)
        return mx.mean(mx.square(slope-truth))

    opt = mlx_optim.AdamW(learning_rate=8e-5, weight_decay=.01)
    mx.eval(latent, condition, pose, cloth, truth, labels, adapters)
    initial_memory = mx.get_active_memory()
    mx.reset_peak_memory()
    print(f"START MLX velocity 1/1 {shape}", flush=True)
    start = perf_counter()
    value, grads = mx.value_and_grad(loss)(adapters)
    runtime.adapters = {}
    norm = mx.sqrt(sum(mx.sum(mx.square(gradient)) for gradient in grads.values()))
    mx.eval(value, norm, grads)
    calculus = perf_counter()-start
    loss_value, gradient_norm = float(value), float(norm)
    if not isfinite(loss_value) or not isfinite(gradient_norm) or gradient_norm <= 0:
        raise FloatingPointError("MLX update needs finite loss and nonzero finite gradient")
    clip = mx.minimum(1., 1./(norm+1e-6))
    updated = opt.apply_gradients({key: grad*clip for key, grad in grads.items()}, adapters)
    mx.eval(updated, opt.state)
    elapsed = perf_counter()-start
    args.output.mkdir(parents=True, exist_ok=True)
    pending = args.output / "adapter.tmp.safetensors"
    mx.save_safetensors(str(pending), updated, metadata={**meta, "local_microbench_loss": "velocity", "local_microbench_updates": "1"})
    pending.replace(args.output / "adapter.safetensors")
    write_json(args.output / "update-metrics.json", {"mode": "velocity", "device": "Apple M5 MLX",
        "dtype": args.dtype, "initial_sha256": sha256(args.initial), "rank": 32, "checkpoint_blocks": True,
        "updates": [{"index": 1, "source": source.name, "shape_hw": shape, "loss": loss_value,
                     "gradient_norm": gradient_norm, "forward_backward_seconds": calculus,
                     "optimizer_seconds": elapsed-calculus, "update_seconds": elapsed,
                     "memory_baseline_bytes": initial_memory, "memory_peak_bytes": mx.get_peak_memory()}]})
    print(f"MLX velocity 1/1 {shape} {elapsed:.2f}s", flush=True)


def run(args):
    from random import Random

    torch.set_num_threads(2)
    sources = approved_sources(args)
    if args.backend == "mlx":
        mlx_velocity_update(args, sources[0])
        return
    if not torch.backends.mps.is_available() or not 1 <= args.updates <= 300:
        raise ValueError("This benchmark needs Apple MPS and 1–300 updates per loss")
    args.output.mkdir(parents=True, exist_ok=True)
    initial = open_image(sources[0] / "garment.png", "RGBA")
    dtype = getattr(torch, args.dtype)
    options = {"source": str(args.source), "dtype": dtype, "load_pose_detector": False}
    native = FashnV15(args.weights, initial, "mps", NATIVE, **options)
    fast = FashnV15(args.weights, initial, "mps", FAST, core=native.core, rope_scale=1.5, **options)
    native.modules._attn_processor = training_attention
    native.checkpoint_blocks = fast.checkpoint_blocks = True
    meta = load_lora(native.core, args.initial, merge=False)
    if meta["rank"] != "32" or meta["alpha"] != "32":
        raise ValueError("Expected the existing rank-32 adapter initialization")
    layers = {name: module for name, module in native.core.named_modules() if isinstance(module, LoRALinear)}
    parameters = [parameter for layer in layers.values() for parameter in (layer.up, layer.down)]
    opt = torch.optim.AdamW(parameters, lr=8e-5, weight_decay=.01, foreach=False)
    metric = None if args.loss == "velocity" else lpips.LPIPS(net="alex").to("mps").eval().requires_grad_(False)
    log = {"mode": args.loss, "updates_planned": args.updates, "device": "Apple M5 MPS", "dtype": args.dtype,
           "initial_sha256": sha256(args.initial), "rank": 32, "checkpoint_blocks": True, "shape_schedule": args.shape,
           "updates": []}
    shapes = {"fast": (fast,), "native": (native,), "alternating": (fast, native)}[args.shape]
    for step in range(args.updates):
        runtime = shapes[step % len(shapes)]
        source = Random(6102+step).choice(sources)
        batch = example(source, runtime)
        opt.zero_grad(set_to_none=True)
        torch.mps.synchronize()
        started = perf_counter()
        print(f"START {args.loss} {step+1}/{args.updates} {runtime.shape}", flush=True)
        with MemoryProbe() as memory:
            loss, extra = loss_for(runtime, batch, metric, step, args.loss, layers)
            torch.mps.synchronize()
            forward = perf_counter()-started
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite M5 micro-benchmark loss")
            loss.backward()
            torch.mps.synchronize()
            backward = perf_counter()-started-forward
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True, foreach=False)
            opt.step()
            torch.mps.synchronize()
            elapsed = perf_counter()-started
        log["updates"].append({"index": step+1, "source": source.name, "shape_hw": runtime.shape, "loss": float(loss.detach()),
                               "teacher_velocity_loss": float(extra["loss"].detach()) if extra is not None else None,
                               "student_interval": extra["student_interval"] if extra is not None else None,
                               "teacher_query_time": extra["teacher_query_time"] if extra is not None else None,
                               "gradient_norm": float(norm), "forward_seconds": forward, "backward_seconds": backward,
                               "optimizer_seconds": elapsed-forward-backward, "update_seconds": elapsed,
                               "memory_baseline": memory.baseline, "memory_sampled_peak": memory.peak})
        opt.zero_grad(set_to_none=True)
        del batch, loss, extra, norm
        torch.mps.empty_cache()
        checkpoint = args.output / "adapter.tmp.safetensors"
        save_file(adapter_state(layers), str(checkpoint), metadata={**meta, "steps": "3", "local_microbench_loss": args.loss,
                                                                   "local_microbench_updates": str(step+1)})
        checkpoint.replace(args.output / "adapter.safetensors")
        write_json(args.output / "update-metrics.json", log)
        print(f"{args.loss} {step+1}/{args.updates} {runtime.shape} {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss", choices=("unrolled", "smd", "velocity"), required=True)
    parser.add_argument("--backend", choices=("mps", "mlx"), default="mps")
    parser.add_argument("--shape", choices=("fast", "native", "alternating"), default="alternating")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--train-cases", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path(".cache/v4-fashn-weights"))
    parser.add_argument("--source", type=Path, default=Path(".cache/fashn-src/src/fashn_vton"))
    parser.add_argument("--initial", type=Path, default=Path("artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors"))
    run(parser.parse_args())
