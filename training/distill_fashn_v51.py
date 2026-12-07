"""Conditionally train a V5.1 adapter on approved fast-canvas trajectories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import cv2
import lpips
import numpy as np
from PIL import Image
from safetensors.torch import save_file
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F

from engine.livemirror_engine import torso_transform
from training.archive import SEED, append_record, read_lines, sha256, write_json
from training.distill_fashn_lora import ALPHA, RANK, adapter_state, adapters, apply_adapter_state, open_image
from training.distill_fashn_v50 import COUNTS, schedule_time, trajectory_loss, unroll
from training.fashn_v15 import BASE_SHA256, FAST, NATIVE, NOISE_VERSION, FashnV15, fit_canvas, pack_noise
from training.prepare_webcam_v51 import source_allowed
from training.teacher_factory import GARMENT
from training.teacher_v51 import MODE_C_NOISE, MODES, PAIR_MANIFEST, SMOKE, project_noise
from training.train_student import psnr, save_atomic


UPDATES = 2000
WEIGHTS = "fashn_v15_fast_lora_v51.safetensors"


def split_pairs(archive, mode):
    buckets = defaultdict(list)
    by_group, by_hash, seen = {}, {}, set()
    for row in read_lines(archive / PAIR_MANIFEST):
        sample, split, category = row["sample_id"], row["split"], row["category_v51"]
        if split not in COUNTS or category not in COUNTS[split] or sample in seen:
            raise ValueError(f"Bad or duplicate split record: {sample}")
        seen.add(sample)
        if by_group.setdefault(row["job_id"], split) != split or by_hash.setdefault(row["parent_sha256"], split) != split:
            raise ValueError(f"Train/validation leakage: {sample}")
        if not row["accepted"]:
            continue
        if (not source_allowed(row) or row["teacher_mode"] != mode or row["teacher_steps"] != 20
                or row["guidance"] != 1.5 or row["base_sha256"] != BASE_SHA256
                or row["noise_version"] != (MODE_C_NOISE if mode == "C" else NOISE_VERSION)):
            raise ValueError(f"Incompatible native pair: {sample}")
        folder = archive / row["pair"]
        for name, key in (("person.png", "person_sha256"), ("teacher.png", "teacher_sha256"),
                          ("fashn_pose.png", "pose_sha256")):
            if sha256(folder / name) != row[key]:
                raise ValueError(f"V5.1 pair checksum mismatch: {sample}/{name}")
        if row["active_box"] != [0, 180, 384, 216]:
            raise ValueError(f"Unexpected centered 16:9 active box: {sample}")
        buckets[split, category].append(row)
    for key, bucket in buckets.items():
        random.Random(SEED).shuffle(bucket)
    missing = {f"{split}/{category}": cap - len(buckets[split, category]) for split, quotas in COUNTS.items()
               for category, cap in quotas.items() if len(buckets[split, category]) < cap}
    if missing:
        raise ValueError(f"Insufficient accepted V5.1 pairs by category: {missing}")
    return {split: [row for category, cap in quotas.items() for row in buckets[split, category][:cap]]
            for split, quotas in COUNTS.items()}


def crop(value):
    return value[..., 180:396, :]


def load_pair(archive, row, runtime, mode):
    folder = archive / row["pair"]
    pixels = open_image(folder / "person.png", "RGB")
    person = runtime.tensor([pixels])
    target = runtime.tensor([open_image(folder / "teacher.png", "RGB")]).float()
    pose = runtime.tensor([open_image(folder / "fashn_pose.png", "L")[..., None]])
    masks = np.stack([open_image(folder / f"{name}.png", "L") for name in ("fabric", "logo", "erase")])
    masks = torch.from_numpy(masks)[None].to(runtime.device, dtype=torch.float32).div_(255.)
    if mode == "C":
        noise = project_noise(pack_noise([row["seed"]], NATIVE, "cpu", torch.float32)).to(runtime.device, runtime.dtype)
    else:
        noise = pack_noise([row["seed"]], FAST, runtime.device, runtime.dtype)
    return pixels, person, target, pose, masks, noise


def flow_priors(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["category_v51"] == "flow":
            groups[row["job_id"]].append((row["frame_index"], i))
    result = {}
    for values in groups.values():
        sorted_rows = sorted(values)
        for (_, older), (_, newer) in zip(sorted_rows, sorted_rows[1:]):
            result[newer] = older
    return result


def refresh_input(archive, prior, current, pixels):
    old, new = archive / prior["pair"], archive / current["pair"]
    key = np.load(old / "pose_active.npy", allow_pickle=False)
    points = np.load(new / "pose_active.npy", allow_pickle=False)
    h, w = 216, 384
    transform, _ = torso_transform(key, points, w, h)
    filtered = open_image(old / "teacher.png", "RGB")[180:396]
    alpha = np.maximum(open_image(old / "fabric.png", "L"), open_image(old / "erase.png", "L")).astype(np.float32) / 255.
    warped = cv2.warpAffine(filtered.astype(np.float32) * alpha[..., None], transform, (w, h))
    matte = cv2.warpAffine(alpha, transform, (w, h))[..., None]
    merged = np.rint(np.clip(warped + pixels[180:396] * (1. - matte), 0, 255)).astype(np.uint8)
    return fit_canvas(merged, FAST, border=cv2.BORDER_REPLICATE)[0]


@torch.inference_mode()
def evaluate(archive, rows, runtime, mode, metric):
    measurements = []
    for row in rows:
        _, person, target, hint, _, noise = load_pair(archive, row, runtime, mode)
        prediction = crop(unroll(runtime, noise, person, hint, 3))
        target = crop(target)
        p, q = (x[0].permute(1, 2, 0).cpu().numpy() for x in (prediction, target))
        measurements.append((float(psnr((prediction + 1) / 2, (target + 1) / 2).mean()),
                             structural_similarity(p, q, data_range=2., channel_axis=2),
                             float(metric(prediction, target).mean())))
    similarity, ssim, distance = np.mean(measurements, axis=0)
    return {"samples": len(rows), "steps": 3, "psnr": similarity, "ssim": ssim, "lpips": distance,
            "passed": bool(similarity >= 28.5 and ssim >= .945 and distance <= .055 and len(rows) >= 60)}


def run(args):
    verification = json.loads((args.archive / SMOKE).read_text())
    mode = verification.get("visual_winner")
    if mode not in MODES or verification["modes"][mode]["qc_passes"] != 3:
        raise ValueError("V5.1 distillation requires the approved three-sample Teacher smoke gate")
    if not torch.cuda.is_available() or sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("V5.1 requires the pinned base and a separate CUDA worker")
    pairs = split_pairs(args.archive, mode)
    training = pairs["train"]
    priors = flow_priors(training)
    if not priors:
        raise ValueError("No adjacent approved Flow pairs for warm refresh")
    scale = 1. if mode == "B" else 1.5
    with Image.open(GARMENT) as garment:
        runtime = FashnV15(args.weights, garment.convert("RGBA"), "cuda", FAST, source=str(args.source),
                           garment_shape=FAST, rope_scale=scale, load_pose_detector=False)
    torch.manual_seed(SEED)
    runtime.checkpoint_blocks = True
    layers = adapters(runtime.core, rank=RANK, alpha=ALPHA)
    parameters = [parameter for layer in layers.values() for parameter in (layer.up, layer.down)]
    optimizer = torch.optim.AdamW(parameters, lr=8e-5, fused=True, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=UPDATES, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=runtime.dtype == torch.float16)
    metric = lpips.LPIPS(net="alex").to(runtime.device).eval().requires_grad_(False)
    logs, checkpoints = args.archive / "training_logs", args.archive / "checkpoints"
    for path in (logs, checkpoints):
        path.mkdir(parents=True, exist_ok=True)
    split_file = logs / "selected_pairs.json"
    write_json(split_file, {split: [row["sample_id"] for row in rows] for split, rows in pairs.items()})
    identity = {"data": sha256(args.archive / PAIR_MANIFEST), "smoke": sha256(args.archive / SMOKE),
                "split": sha256(split_file), "updates": UPDATES}
    resume = checkpoints / "v51_resume.pt"
    step = attempt = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("V5.1 resume input provenance changed")
        apply_adapter_state(layers, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, attempt = state["step"], state["attempt"]
    order = list(range(len(training)))
    random.Random(SEED).shuffle(order)
    while step < UPDATES:
        attempt += 1
        if attempt > 2 * UPDATES:
            raise FloatingPointError("Too many unsuccessful optimizer updates")
        rng = random.Random(SEED ^ (attempt * 7919))
        optimizer.zero_grad(set_to_none=True)
        losses = []
        warm = None
        for slot in range(2):
            horizon = 2 + attempt % 2
            train_unroll = slot == attempt % 2
            refresh = train_unroll and horizon == 2 and rng.random() < .20
            index = rng.choice(sorted(priors)) if refresh else order[(2 * (attempt - 1) + slot) % len(order)]
            pixels, person, target, pose, masks, noise = load_pair(args.archive, training[index], runtime, mode)
            t = schedule_time(runtime, attempt // 2, slot, rng)
            latent = torch.lerp(noise.float(), target, t[:, None, None, None]).to(runtime.dtype)
            velocity = runtime.velocity(latent, t.to(runtime.dtype), person, pose).float()
            loss = F.mse_loss(velocity, target - noise.float())
            if train_unroll:
                warm = runtime.tensor([refresh_input(args.archive, training[priors[index]], training[index], pixels)]) if refresh else None
                prediction = unroll(runtime, noise, person, pose, horizon, warm)
                loss = loss + trajectory_loss(crop(prediction), crop(target), masks, metric)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite V5.1 loss at attempt {attempt}")
            scaler.scale(loss / 2).backward()
            losses.append(float(loss.detach()))
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updated = scaler.get_scale() >= old_scale
        if updated:
            step += 1
            scheduler.step()
        append_record(logs / "metrics_history.jsonl", {"step": step, "attempt": attempt, "updated": updated,
                      "loss": float(np.mean(losses)), "used_warm_refresh": warm is not None})
        if updated and (step <= 4 or step % 25 == 0):
            print(f"V5.1 step {step}/{UPDATES} loss={np.mean(losses):.5f}", flush=True)
        if updated and (step == 1 or step % 50 == 0 or step == UPDATES):
            save_atomic(resume, {"identity": identity, "lora": adapter_state(layers), "step": step, "attempt": attempt,
                                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()})
    validation = evaluate(args.archive, pairs["val"], runtime, mode, metric)
    write_json(logs / "validation.json", validation)
    weight = checkpoints / WEIGHTS
    staging = weight.with_suffix(".tmp")
    save_file(adapter_state(layers), str(staging), metadata={"architecture": "FASHN-VTON-1.5-Fast-LoRA-V5.1",
              "base_sha256": BASE_SHA256, "rank": str(RANK), "alpha": str(ALPHA), "steps": "3", "guidance": "1.0",
              "canvas": "576,384", "rope_scale": str(scale), "teacher_mode": mode, "weight_step": str(step),
              "validation_passed": str(validation["passed"]).lower()})
    staging.replace(weight)
    print(f"V5.1 validation {validation}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v51"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    run(p.parse_args())
