"""Run gated Rank-16 three-step V5.3 distillation at two canvas sizes."""

import argparse
from collections import defaultdict
from pathlib import Path
import random

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from safetensors.torch import save_file
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F

from engine.livemirror_engine import torso_transform
from training.archive import SEED, append_record, read_lines, sha256, write_json
from training.distill_fashn_lora import adapter_state, adapters, apply_adapter_state, open_image
from training.distill_fashn_v50 import schedule_time, sobel, unroll
from training.fashn_v15 import BASE_SHA256, FAST, NATIVE, FashnV15, pack_noise
from training.prepare_webcam_v53 import require_entry_gate
from training.teacher_factory import GARMENT
from training.teacher_v51 import project_noise
from training.teacher_v53 import REQUIRED, TEACHER_MANIFEST
from training.train_student import psnr, save_atomic, weighted_mean


RANK, ALPHA, UPDATES = 16, 16, 2000
FINAL = "fashn_v15_fast_lora_v53.safetensors"


def reviewed_pairs(archive):
    require_entry_gate(archive)
    splits = defaultdict(list)
    by_job, by_parent, seen = {}, {}, set()
    for row in read_lines(archive / TEACHER_MANIFEST):
        key, split = row["sample_id"], row["split"]
        if key in seen or split not in REQUIRED:
            raise ValueError(f"Duplicate or unknown V5.3.1 split for {key}")
        seen.add(key)
        if by_job.setdefault(row["job_id"], split) != split or by_parent.setdefault(row["parent_sha256"], split) != split:
            raise ValueError(f"Train/validation leakage for {key}")
        if not row["accepted"]:
            continue
        if (row["mode"] != "v53" or row["steps"] != 20 or row["guidance"] != 1.5 or row["pad_mode"] != "zero"
                or tuple(row["shape"]) != NATIVE or row["base_sha256"] != BASE_SHA256):
            raise ValueError(f"V5.3 label provenance mismatch for {key}")
        for name, digest in row["files"].items():
            if sha256(archive / row["pair"] / name) != digest:
                raise ValueError(f"V5.3 pair SHA-256 mismatch: {key}/{name}")
        splits[split].append(row)
    counts = {split: len(splits[split]) for split in REQUIRED}
    if any(counts[split] < REQUIRED[split] for split in REQUIRED):
        raise ValueError(f"V5.3.1 Teacher accepted-pair gate: {counts}")
    return splits


def resize(array, shape, interp=cv2.INTER_AREA):
    return cv2.resize(array, shape[::-1], interpolation=interp) if array.shape[:2] != shape else array


def rgb8(tensor):
    return np.rint(np.clip((tensor[0].float().permute(1, 2, 0).cpu().numpy() + 1.) * 127.5, 0, 255)).astype(np.uint8)


def active_slice(row, shape):
    x, y, w, h = row["active_box"]
    scale = shape[0] / NATIVE[0]
    return np.s_[..., round(y * scale):round((y + h) * scale), round(x * scale):round((x + w) * scale)]


def load_pair(archive, row, runtime):
    folder, shape = archive / row["pair"], runtime.shape
    source = resize(open_image(folder / "condition.png", "RGB"), shape)
    target = runtime.tensor([resize(open_image(folder / "target.png", "RGB"), shape)]).float()
    pose = resize(open_image(folder / "fashn_pose.png", "L"), shape, cv2.INTER_NEAREST_EXACT)
    masks = np.stack([resize(open_image(folder / f"{name}.png", "L"), shape) for name in ("fabric", "logo", "erase")])
    weights = torch.from_numpy(masks).to(runtime.device, torch.float32)[None] / 255.
    noise = pack_noise([row["seed"]], NATIVE, "cpu", torch.float32)
    if shape == FAST:
        noise = project_noise(noise)
    return source, target, runtime.tensor([pose[..., None]]), weights, noise.to(runtime.device, runtime.dtype)


def adjacent_flows(rows):
    groups = defaultdict(dict)
    for index, row in enumerate(rows):
        if row["category_v53"] == "flow":
            groups[row["job_id"]][int(row["frame_index"])] = index
    return {index: group[frame - 1] for group in groups.values() for frame, index in group.items() if frame - 1 in group}


def padded_pose(archive, row):
    points = np.load(archive / row["pair"] / "pose33_roi.npy", allow_pickle=False)
    x, y, w, h = row["active_box"]
    points[:, :2] = (points[:, :2] * (w, h) + (x, y)) / (NATIVE[1], NATIVE[0])
    return points


def warm_initial(archive, previous, current, source, runtime):
    folder = archive / previous["pair"]
    h, w = runtime.shape
    old, new = padded_pose(archive, previous), padded_pose(archive, current)
    transform, _ = torso_transform(old, new, w, h)
    frame = resize(open_image(folder / "target.png", "RGB"), (h, w)).astype(np.float32)
    alpha = np.maximum(*(resize(open_image(folder / f"{name}.png", "L"), (h, w)) for name in ("fabric", "erase")))
    alpha = alpha.astype(np.float32) / 255
    color = cv2.warpAffine(frame * alpha[..., None], transform, (w, h))
    matte = cv2.warpAffine(alpha, transform, (w, h))
    merged = np.rint(np.clip(color + source * (1 - matte[..., None]), 0, 255)).astype(np.uint8)
    return runtime.tensor([merged])


def image_loss(prediction, target, masks, perceptual):
    fabric, logo, erase = masks.chunk(3, dim=1)
    support = F.max_pool2d(logo, 7, stride=1, padding=3)
    boundary = F.max_pool2d(fabric, 5, stride=1, padding=2) + F.max_pool2d(-fabric, 5, stride=1, padding=2)
    delta = (prediction - target).abs()
    return (delta.mean() + .35 * perceptual(prediction, target).mean()
            + 3 * (weighted_mean(delta, fabric) + weighted_mean(delta, logo))
            + 1.5 * weighted_mean((sobel(prediction) - sobel(target)).abs(), (support + boundary).clamp(0, 1))
            + 2 * weighted_mean(delta, erase))


@torch.inference_mode()
def validate(archive, rows, runtimes, metric, step):
    results = {}
    tiles = Image.new("RGB", (960, 6 * 148), "#151922")
    captions = ImageDraw.Draw(tiles)
    for runtime in runtimes:
        scores = []
        for index, row in enumerate(rows):
            source, target, pose, _, noise = load_pair(archive, row, runtime)
            region = active_slice(row, runtime.shape)
            image = unroll(runtime, noise, runtime.tensor([source]), pose, 3)
            pred, truth = image[region], target[region]
            scores.append((float(psnr((pred + 1) / 2, (truth + 1) / 2).mean()),
                           structural_similarity(rgb8(pred), rgb8(truth), data_range=255, channel_axis=2),
                           float(metric(pred, truth).mean())))
            if index < 6 and runtime.shape == NATIVE:
                y = index * 148
                captions.text((5, y + 3), f"{row['sample_id']}  |  Gray condition · 20-step Teacher · 3-step student", fill="white")
                for col, array in enumerate((source[region[-2:]], rgb8(truth), rgb8(pred))):
                    tile = ImageOps.pad(Image.fromarray(array), (320, 125), color="#151922")
                    tiles.paste(tile, (320 * col, y + 22))
        p, s, l = np.mean(scores, axis=0)
        results[f"{runtime.shape[0]}x{runtime.shape[1]}"] = {"samples": len(rows), "psnr": p, "ssim": s, "lpips": l}
    tiles.save(archive / "evaluations" / f"v531-progress-{step:04d}.jpg", quality=92)
    return results


def finish_checkpoint(archive, checkpoints, runtimes, rows, metric, step, provenance, state):
    validation = archive / "evaluations" / f"v531-validation-{step:04d}.json"
    if not validation.is_file():
        write_json(validation, validate(archive, rows, runtimes, metric, step))
    if step == UPDATES:
        metadata = {"base_sha256": BASE_SHA256, "rank": str(RANK), "alpha": str(ALPHA), "steps": "3",
                    "agnostic_mode": "v53", "pad_mode": "zero", "global_step": str(step), "pairs_sha256": provenance}
        staged = checkpoints / f"{FINAL}.tmp"
        save_file(state, str(staged), metadata=metadata)
        staged.replace(checkpoints / FINAL)


def train(args):
    archive = args.archive
    splits = reviewed_pairs(archive)
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("V5.3 distillation base hash mismatch")
    with Image.open(GARMENT) as asset:
        garment = asset.convert("RGBA")
    common = {"source": str(args.source), "pad_mode": "zero", "load_pose_detector": False}
    native = FashnV15(args.weights, garment, args.device, NATIVE, **common)
    fast = FashnV15(args.weights, garment, args.device, FAST, core=native.core, rope_scale=1.5, **common)
    native.checkpoint_blocks = fast.checkpoint_blocks = True
    torch.manual_seed(SEED)
    layers = adapters(native.core, rank=RANK, alpha=ALPHA)
    params = [parameter for layer in layers.values() for parameter in (layer.up, layer.down)]
    opt = torch.optim.AdamW(params, lr=8e-5, fused=True, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, UPDATES, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=native.dtype == torch.float16)
    perceptual = lpips.LPIPS(net="alex").to(native.device).eval().requires_grad_(False)
    train_rows, val_rows = splits["train"], splits["val"]
    adjacent = adjacent_flows(train_rows)
    if not adjacent:
        raise ValueError("Need adjacent accepted Flow frames for warm-refresh distillation")
    logs, checkpoints = archive / "training_logs", archive / "checkpoints"
    for folder in (logs, checkpoints, archive / "evaluations"):
        folder.mkdir(parents=True, exist_ok=True)
    provenance = sha256(archive / TEACHER_MANIFEST)
    identity = {"pairs_sha256": provenance, "base_sha256": BASE_SHA256, "rank": RANK, "updates": UPDATES}
    resume = checkpoints / "v531_resume.pt"
    step = attempt = 0
    if resume.exists():
        state = torch.load(resume, map_location=native.device, weights_only=True)
        if state["identity"] != identity:
            raise ValueError("V5.3 distillation resume provenance changed")
        apply_adapter_state(layers, state["lora"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, attempt = state["step"], state["attempt"]
        if step and step % 250 == 0:
            finish_checkpoint(archive, checkpoints, (native, fast), val_rows, perceptual, step, provenance, state["lora"])
    while step < UPDATES:
        attempt += 1
        if attempt > UPDATES * 2:
            raise RuntimeError("Exceeded maximum skipped optimizer updates")
        runtime = fast if step % 4 == 3 else native
        rng = random.Random(SEED ^ attempt * 7919)
        refresh = step % 5 == 4
        index = rng.choice(sorted(adjacent)) if refresh else rng.randrange(len(train_rows))
        row = train_rows[index]
        source, target, pose, masks, noise = load_pair(archive, row, runtime)
        condition = runtime.tensor([source])
        warm = warm_initial(archive, train_rows[adjacent[index]], row, source, runtime) if refresh else None
        progress = schedule_time(runtime, step, 0, rng)
        latent = torch.lerp(noise.float(), target, progress[:, None, None, None]).to(runtime.dtype)
        velocity = runtime.velocity(latent, progress.to(runtime.dtype), condition, pose).float()
        predicted = unroll(runtime, noise, condition, pose, 3, warm)
        region = active_slice(row, runtime.shape)
        mse = F.mse_loss(velocity, target - noise.float())
        loss = mse + image_loss(predicted[region], target[region], masks[region], perceptual)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite V5.3 loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=not scaler.is_enabled())
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < before:
            continue
        scheduler.step()
        step += 1
        append_record(logs / "v531_metrics_history.jsonl", {"step": step, "attempt": attempt, "loss": float(loss.detach()),
                      "velocity_mse": float(mse.detach()), "shape": runtime.shape, "warm_refresh": refresh})
        if step <= 4 or step % 25 == 0:
            print(f"V5.3 distill {step}/{UPDATES} loss={float(loss.detach()):.5f}", flush=True)
        if step % 250 == 0:
            state = adapter_state(layers)
            metadata = {"base_sha256": BASE_SHA256, "rank": str(RANK), "alpha": str(ALPHA), "steps": "3",
                        "agnostic_mode": "v53", "pad_mode": "zero", "global_step": str(step), "pairs_sha256": provenance}
            save_file(state, str(checkpoints / f"v531-step-{step:04d}.safetensors"), metadata=metadata)
            save_atomic(resume, {"identity": identity, "step": step, "attempt": attempt, "lora": state,
                                 "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()})
            del velocity, predicted, loss, latent
            opt.zero_grad(set_to_none=True)
            finish_checkpoint(archive, checkpoints, (native, fast), val_rows, perceptual, step, provenance, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "weights", "source"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train(args)
