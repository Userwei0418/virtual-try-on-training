"""Train the native 16:9, pruned-garment FASHN adapter on exact Reflow pairs."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import json
import random

import cv2
import lpips
import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from engine.livemirror_engine import torso_transform
from training.archive import SEED, append_record, read_lines, sha256, write_json
from training.distill_fashn_lora import ALPHA, RANK, adapter_state, adapters, apply_adapter_state, open_image, validate
from training.fashn_v15 import BASE_SHA256, GARMENT_SHAPE, NOISE_VERSION, WEBCAM_NATIVE, FashnV15, pack_noise
from training.prepare_webcam_v50 import eligible_sources
from training.teacher_factory import GARMENT
from training.teacher_v50 import GUIDANCE, MANIFEST, MIN_PSNR, PREFLIGHT, TEACHER_STEPS
from training.train_student import save_atomic, weighted_mean


UPDATES = 2000
RELEASE = "fashn_v15_fast_lora_v50.safetensors"
COUNTS = {"train": {"desk": 420, "bulk": 368, "flow": 262}, "val": {"desk": 24, "bulk": 21, "flow": 15}}


def read_paired_splits(archive):
    bins = defaultdict(list)
    jobs, seen, parent_hashes = {}, set(), {}
    garment_sha256 = sha256(GARMENT)
    allowed_sources = {r["sample_id"] for r in eligible_sources(archive)}
    for row in read_lines(archive / MANIFEST):
        split = row["split"]
        label = row["category_v50"]
        sample = row["sample_id"]
        if split not in COUNTS or label not in COUNTS[split] or sample in seen:
            raise ValueError(f"Invalid or duplicate record {sample}")
        seen.add(sample)
        if jobs.setdefault(row["job_id"], split) != split or parent_hashes.setdefault(row["parent_sha256"], split) != split:
            raise ValueError(f"Train/validation leakage for {sample}")
        if not row["accepted"] or sample not in allowed_sources:
            continue
        if (row["native_shape"] != list(WEBCAM_NATIVE) or row["garment_shape"] != list(GARMENT_SHAPE)
                or row["diffusion_steps"] != TEACHER_STEPS or row["guidance"] != GUIDANCE
                or row["noise_version"] != NOISE_VERSION or row["teacher_base_sha256"] != BASE_SHA256
                or row["teacher_garment_pruned"] or row["garment_sha256"] != garment_sha256
                or row["source_kind"] not in ("licensed_photo", "flow_photoreal")):
            raise ValueError(f"Teacher trajectory is not eligible: {sample}")
        folder = archive / row["pair"]
        for file, checksum in (("person.png", "input_sha256"), ("teacher.png", "teacher_sha256"),
                               ("fashn_pose.png", "pose_condition_sha256")):
            if sha256(folder / file) != row[checksum]:
                raise ValueError(f"Teacher data SHA-256 mismatch: {sample}/{file}")
        bins[split, label].append(row)
    missing = {f"{split}/{category}": required - len(bins[split, category])
               for split, categories in COUNTS.items() for category, required in categories.items()
               if len(bins[split, category]) < required}
    if missing:
        raise ValueError(f"Missing approved native Teacher pairs by split/category: {missing}")
    for records in bins.values():
        random.Random(SEED).shuffle(records)
    return {split: [row for label, limit in buckets.items() for row in bins[split, label][:limit]]
            for split, buckets in COUNTS.items()}


class WebcamPairs(torch.utils.data.Dataset):
    def __init__(self, archive, rows, *, validation=False):
        self.archive, self.rows, self.validation = archive, rows, validation
        self.previous = {}
        flows = defaultdict(list)
        for i, row in enumerate(rows):
            if row["category_v50"] == "flow":
                flows[row["job_id"]].append((row["frame_index"], i))
        for grouped in flows.values():
            ordered = sorted(grouped)
            for (_, old), (_, current) in zip(ordered, ordered[1:]):
                self.previous[current] = old

    def __len__(self):
        return len(self.rows)

    def folder(self, index):
        return self.archive / self.rows[index]["pair"]

    def __getitem__(self, index):
        row, folder = self.rows[index], self.folder(index)
        person, teacher, pose = [open_image(folder / name, "RGB" if i < 2 else "L").copy()
                                 for i, name in enumerate(("person.png", "teacher.png", "fashn_pose.png"))]
        masks = np.stack([open_image(folder / f"{name}.png", "L") for name in ("fabric", "logo", "erase")])
        masks = masks.astype(np.float32) / 255.
        if self.validation:
            return person, teacher, pose[..., None], masks[:1], row["seed"]
        return person, teacher, pose[..., None], masks, row["seed"]

    def warm_refresh(self, index, person):
        before, after = self.folder(self.previous[index]), self.folder(index)
        old_pose = np.load(before / "pose33.npy", allow_pickle=False)
        new_pose = np.load(after / "pose33.npy", allow_pickle=False)
        height, width = WEBCAM_NATIVE
        transform, _ = torso_transform(old_pose, new_pose, width, height)
        teacher = open_image(before / "teacher.png", "RGB")
        alpha = np.maximum(open_image(before / "fabric.png", "L"), open_image(before / "erase.png", "L")) / 255.
        as_float = np.float32(alpha)
        premultiplied = cv2.warpAffine(teacher.astype(np.float32) * as_float[..., None], transform, (width, height))
        matte = cv2.warpAffine(as_float, transform, (width, height))[..., None]
        return np.uint8(np.rint(np.clip(premultiplied + person * (1. - matte), 0, 255)))


def sobel(rgb):
    dtype, device = rgb.dtype, rgb.device
    kernel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=dtype, device=device) / 8.
    kernel = torch.stack((kernel, kernel.T)).unsqueeze(1).repeat(rgb.shape[1], 1, 1, 1)
    return F.conv2d(F.pad(rgb, (1, 1, 1, 1), mode="replicate"), kernel, groups=rgb.shape[1])


def trajectory_loss(prediction, target, masks, metric):
    fabric, logo, erase = masks.chunk(3, dim=1)
    logo_nearby = F.max_pool2d(logo, 7, stride=1, padding=3)
    fabric_edge = F.max_pool2d(fabric, 5, stride=1, padding=2) + F.max_pool2d(-fabric, 5, stride=1, padding=2)
    difference = (prediction - target).abs()
    edge = weighted_mean((sobel(prediction) - sobel(target)).abs(), (logo_nearby + fabric_edge).clamp(0, 1))
    return (difference.mean() + .35 * metric(prediction, target).mean()
            + 3. * weighted_mean(difference, fabric + 3. * logo) + 1.5 * edge + 2. * weighted_mean(difference, erase))


def unroll(runtime, noise, person, pose, steps, warm=None, *, observe=None):
    t0 = .28 if warm is not None else 0.
    schedule = [t0 + (1. - t0) * time for time in runtime.utils.get_rf_schedule(steps, mu=1.5)]
    value = torch.lerp(noise.float(), warm.float(), t0).to(runtime.dtype) if warm is not None else noise
    for index, (now, later) in enumerate(zip(schedule[:-1], schedule[1:], strict=True)):
        progress = torch.full((len(value),), now, device=runtime.device, dtype=runtime.dtype)
        slope = runtime.velocity(value, progress, person, pose)
        if observe is not None:
            observe(index, now, later, value, slope)
        value = value + (later - now) * slope
    return value.float().clamp(-1, 1)


def schedule_time(runtime, attempt, offset, rng):
    if (attempt + offset) % 2:
        step = rng.choice(runtime.utils.get_rf_schedule(3, mu=1.5)[:-1])
        progress = float(np.clip(step + rng.uniform(-.015, .015), .001, .999))
    else:
        progress = rng.uniform(.01, .99)
    return torch.tensor([progress], dtype=torch.float32, device=runtime.device)


def passes(val):
    return val["samples"] >= 60 and val["psnr"] >= 28.80 and val["ssim"] >= .948 and val["lpips"] <= .052


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Use a separate CUDA runtime for V5.0 training")
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Unexpected FASHN base checkpoint")
    preflight = json.loads((args.archive / PREFLIGHT).read_text())
    halo = preflight.get("selected_dilation")
    approved = next((v for v in preflight["variants"] if v["dilation"] == halo), None)
    if (not preflight["passed"] or preflight["checkpoint"] != BASE_SHA256 or preflight["garment_sha256"] != sha256(GARMENT)
            or not approved or len(approved["samples"]) != 3 or min(x["psnr_db"] for x in approved["samples"]) < MIN_PSNR):
        raise ValueError("The native 34 dB zero-LoRA pruning preflight has not passed")
    splits = read_paired_splits(args.archive)
    training = WebcamPairs(args.archive, splits["train"])
    validation = WebcamPairs(args.archive, splits["val"], validation=True)
    log = args.archive / "training_logs"
    checkpoint = args.archive / "checkpoints"
    log.mkdir(parents=True, exist_ok=True)
    checkpoint.mkdir(parents=True, exist_ok=True)
    roster = log / "selected_pairs.json"
    selection = {split: [row["sample_id"] for row in rows] for split, rows in splits.items()}
    write_json(roster, selection)
    identity = {"split_sha256": sha256(roster), "manifest_sha256": sha256(args.archive / MANIFEST),
                "preflight_sha256": sha256(args.archive / PREFLIGHT), "updates": args.updates}
    with Image.open(GARMENT) as garment:
        runtime = FashnV15(args.weights, garment.convert("RGBA"), "cuda", WEBCAM_NATIVE, source=str(args.source),
                           garment_shape=GARMENT_SHAPE, prune_garment_bg=True, garment_dilation=halo, load_pose_detector=False)
    if runtime.garment_tokens.shape[1] != approved["active_tokens"]:
        raise ValueError("The active garment patches do not match the preflight")
    torch.manual_seed(SEED)
    runtime.checkpoint_blocks = True
    layers = adapters(runtime.core, rank=RANK, alpha=ALPHA)
    params = [parameter for layer in layers.values() for parameter in (layer.up, layer.down)]
    optimizer = torch.optim.AdamW(params, lr=8e-5, fused=True, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.updates, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=runtime.dtype == torch.float16)
    metric = lpips.LPIPS(net="alex").to(runtime.device).eval().requires_grad_(False)
    state_file = checkpoint / "v50_resume.pt"
    step = attempt = 0
    if state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Training inputs or schedule changed since checkpoint")
        apply_adapter_state(layers, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, attempt = state["step"], state["attempt"]
    order = list(range(len(training)))
    random.Random(SEED).shuffle(order)
    prior_indices = sorted(training.previous)
    if not prior_indices:
        raise ValueError("No adjacent training Flow pairs for pose-warped SDEdit refresh")
    start = perf_counter()
    while step < args.updates:
        attempt += 1
        if attempt > args.updates * 2:
            raise FloatingPointError("Too many FP16 overflow retries")
        rng = random.Random(SEED ^ (attempt * 7919))
        optimizer.zero_grad(set_to_none=True)
        losses, velocity_losses, refresh_batches = [], [], 0
        for offset in range(2):
            index = order[(2 * (attempt - 1) + offset) % len(order)]
            train_unroll = offset == attempt % 2
            horizon = 2 + (attempt % 2)
            refresh = train_unroll and horizon == 2 and rng.random() < .20
            if refresh:
                index = rng.choice(prior_indices)
                refresh_batches += 1
            pixels, teacher, hint, masks, seed = training[index]
            person, pose = runtime.tensor([pixels]), runtime.tensor([hint])
            target = torch.from_numpy(teacher).to(runtime.device, torch.float32).permute(2, 0, 1)[None].div_(127.5).sub_(1.)
            masks = torch.from_numpy(masks)[None].to(runtime.device)
            noise = pack_noise([seed], WEBCAM_NATIVE, runtime.device, runtime.dtype)
            t = schedule_time(runtime, attempt, offset, rng)
            interpolated = torch.lerp(noise.float(), target, t[:, None, None, None]).to(runtime.dtype)
            flow = F.mse_loss(runtime.velocity(interpolated, t.to(runtime.dtype), person, pose).float(), target - noise.float())
            loss = flow
            if train_unroll:
                warm = runtime.tensor([training.warm_refresh(index, pixels)]) if refresh else None
                loss = flow + trajectory_loss(unroll(runtime, noise, person, pose, horizon, warm), target, masks, metric)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite loss at attempt {attempt}")
            scaler.scale(loss / 2).backward()
            losses.append(float(loss.detach()))
            velocity_losses.append(float(flow.detach()))
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updated = scaler.get_scale() >= old_scale
        if updated:
            step += 1
            scheduler.step()
        append_record(log / "metrics_history.jsonl", {"step": step, "attempt": attempt, "updated": updated,
                      "loss": float(np.mean(losses)), "reflow": float(np.mean(velocity_losses)),
                      "warm_refresh_batches": refresh_batches, "elapsed_s": perf_counter() - start})
        if updated and (step <= 4 or step % 25 == 0):
            print(f"V5.0 step {step}/{args.updates} loss={np.mean(losses):.5f}", flush=True)
        if updated and (step == 1 or step % 50 == 0 or step == args.updates):
            save_atomic(state_file, {"identity": identity, "step": step, "attempt": attempt, "lora": adapter_state(layers),
                                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()})
    score = validate(runtime, validation, metric, 3)
    write_json(log / "validation.json", {**score, "passed": passes(score), "weight_step": step})
    candidate = checkpoint / RELEASE
    staging = candidate.with_suffix(".tmp")
    save_file(adapter_state(layers), str(staging), metadata={"architecture": "FASHN-VTON-1.5-Fast-LoRA-V5.0",
              "base_sha256": BASE_SHA256, "rank": str(RANK), "alpha": str(ALPHA), "training_weight_step": str(step),
              "guidance": "1.0", "steps": "3", "noise_version": NOISE_VERSION, "native_shape": "432,768",
              "garment_shape": "576,384", "garment_dilation": str(halo), "validation_passed": str(passes(score)).lower()})
    staging.replace(candidate)
    print(f"V5.0 validation {score}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v50"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--updates", type=int, default=UPDATES)
    args = p.parse_args()
    if args.updates < 1:
        p.error("At least one optimizer update is required")
    run(args)
