"""Fine-tune the rank-32 Fast-LoRA across the V6.0 garment library."""

import argparse
from collections import defaultdict
import json
from math import ceil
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

from training.archive import SEED, append_record, read_lines, sha256, write_json
from training.distill_fashn_lora import LoRALinear, adapter_state, apply_adapter_state, load_lora
from training.distill_fashn_v50 import schedule_time, unroll
from training.distill_fashn_v53 import active_slice, image_loss, load_pair, rgb8, warm_initial
from training.fashn_v15 import BASE_SHA256, FAST, NATIVE, NOISE_VERSION, FashnV15
from training.garments_v60 import active_catalog
from training.pose_and_losses import MultiScalePatchDiscriminator
from training.teacher_factory import GARMENT
from training.teacher_v60 import LEDGER, REQUIRED, UNSEEN
from training.train_student import psnr, save_atomic


def reviewed(args):
    rows = active_catalog(args.garments) if args.pad_mode != "zero" else read_lines(args.garments / "manifest.jsonl")
    garment_rows = {r["garment_id"]: r for r in rows}
    optimized_garments = {row["garment_id"] for row in read_lines(args.archive / LEDGER)}
    splits, seen, people, jobs = defaultdict(list), set(), {}, {}
    for row in read_lines(args.archive / LEDGER) + read_lines(args.archive / UNSEEN):
        pair, split = row["sample_id"], row["split"]
        if pair in seen or split not in ("train", "val", "unseen_eval"):
            raise ValueError("Duplicate pair or invalid V6.0 split")
        seen.add(pair)
        person_split = "train" if split == "train" else "holdout"
        if (people.setdefault(row["parent_sha256"], person_split) != person_split
                or jobs.setdefault(row["job_id"], person_split) != person_split):
            raise ValueError("Training and evaluation people overlap")
        garment = garment_rows[row["garment_id"]]
        development = row.get("development_eval", False)
        expected = "heldout" if split == "unseen_eval" and not development else "train"
        if development and (split != "unseen_eval" or row["garment_id"] in optimized_garments):
            raise ValueError("Development garment overlaps the optimization manifest")
        if (garment["split"] != expected or row["garment_path"] != garment["path"]
                or garment["sha256"] != row["garment_sha256"]):
            raise ValueError("Training and evaluation garment assets overlap or changed")
        if not row["accepted"]:
            continue
        if (row["base_sha256"] != BASE_SHA256 or row["noise_version"] != NOISE_VERSION or row["steps"] != 20
                or row["guidance"] != 1.5 or row["pad_mode"] != args.pad_mode or tuple(row["shape"]) != NATIVE):
            raise ValueError("Invalid V6.0 Teacher provenance")
        for file, checksum in row["files"].items():
            if sha256(args.archive / row["pair"] / file) != checksum:
                raise ValueError(f"Teacher pair payload changed: {pair}/{file}")
        splits[split].append(row)
    train_count = len({row["garment_id"] for row in splits["train"]})
    if (train_count < 200 or any(len(splits[split]) < n for split, n in REQUIRED.items())
            or len(splits["unseen_eval"]) < 8):
        raise ValueError(f"Insufficient accepted training or unseen evaluation pairs: { {k: len(v) for k,v in splits.items()} }")
    return splits


def adjacent(rows):
    groups = defaultdict(dict)
    for index, row in enumerate(rows):
        if row["category_v53"] == "flow":
            groups[(row["job_id"], row["garment_id"])][int(row["frame_index"])] = index
    return {index: group[frame-1] for group in groups.values() for frame, index in group.items() if frame-1 in group}


def garment(runtime, directory, row):
    path = directory / row["garment_path"]
    if sha256(path) != row["garment_sha256"]:
        raise ValueError(f"Garment checksum changed: {row['garment_id']}")
    with Image.open(path) as image:
        runtime.set_garment(image)


@torch.inference_mode()
def validate(args, runtime, groups, metric, step):
    receipts = {}
    sheet = Image.new("RGB", (900, 8 * 155), "#171920")
    caption = ImageDraw.Draw(sheet)
    for name, rows in groups.items():
        scores = []
        for index, row in enumerate(rows):
            garment(runtime, args.garments, row)
            source, target, pose, weights, noise = load_pair(args.archive, row, runtime)
            region = active_slice(row, runtime.shape)
            predicted = unroll(runtime, noise, runtime.tensor([source]), pose, 3)
            prediction, truth = predicted[region], target[region]
            scores.append((float(psnr((prediction+1)/2, (truth+1)/2).mean()),
                           structural_similarity(rgb8(prediction), rgb8(truth), data_range=255, channel_axis=2),
                           float(metric(prediction, truth).mean())))
            if name == "unseen" and index < 8:
                y = index * 155
                with Image.open(args.garments / row["garment_path"]) as cloth:
                    tiles = (cloth.convert("RGB"), Image.fromarray(rgb8(truth)), Image.fromarray(rgb8(prediction)))
                caption.text((7, y + 3), f'{row["garment_category"]}  |  Unseen garment · Teacher · 3-step student', fill="white")
                for col, tile in enumerate(tiles):
                    sheet.paste(ImageOps.pad(tile, (300, 132), color="#171920"), (col * 300, y + 19))
        p, s, l = np.mean(scores, axis=0)
        receipts[name] = {"samples": len(rows), "psnr_db": p, "ssim": s, "lpips": l}
    sheet.save(args.archive / "evaluations" / f"unseen-progress-{step:05d}.jpg", quality=92)
    return receipts


def train(args):
    splits = reviewed(args)
    train_rows = splits["train"]
    refresh_rows = adjacent(train_rows)
    if not refresh_rows:
        raise ValueError("No accepted adjacent same-garment Flow examples")
    feasibility = json.loads((args.archive / "evaluations/v60-feasibility.json").read_text())
    shape = tuple(feasibility.get("release_serving_canvas_hw") or feasibility["provisional_serving_canvas_hw"])
    if shape not in (NATIVE, FAST):
        raise ValueError("Invalid V6.0 serving canvas")
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("V6.0 distillation base-weight hash mismatch")
    with Image.open(GARMENT) as source:
        initial = source.convert("RGBA")
    options = {"source": str(args.source), "pad_mode": args.pad_mode, "load_pose_detector": False}
    native = FashnV15(args.weights, initial, args.device, NATIVE, **options)
    fast = FashnV15(args.weights, initial, args.device, FAST, core=native.core, rope_scale=1.5, **options)
    primary, secondary = (native, fast) if shape == NATIVE else (fast, native)
    native.checkpoint_blocks = fast.checkpoint_blocks = True
    original = load_lora(native.core, args.step1250, merge=False)
    if original.get("training_weight_step") != "1250" or original.get("rank") != "32" or original.get("alpha") != "32":
        raise ValueError("V6.0 requires the verified Step-1250 rank-32 initialization")
    layers = {name: module for name, module in native.core.named_modules() if isinstance(module, LoRALinear)}
    parameters = [weight for layer in layers.values() for weight in (layer.up, layer.down)]
    optimizer = torch.optim.AdamW(parameters, lr=8e-5, fused=True, weight_decay=.01)
    updates = max(6000, ceil(1.5 * len(train_rows)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=primary.dtype == torch.float16)
    metric = lpips.LPIPS(net="alex").to(primary.device).eval().requires_grad_(False)
    discriminator = MultiScalePatchDiscriminator(base_ch=24).to(primary.device)
    disc_opt = torch.optim.AdamW(discriminator.parameters(), lr=1e-4, weight_decay=.01)
    check, logs = args.archive / "checkpoints", args.archive / "training_logs"
    for directory in (check, logs):
        directory.mkdir(parents=True, exist_ok=True)
    resume = check / "distill-resume.pt"
    identity = {"pairs_sha256": sha256(args.archive / LEDGER), "initial_sha256": sha256(args.step1250),
                "garments_sha256": sha256(args.garments / "manifest.jsonl"), "updates": updates, "shape": shape}
    if args.pad_mode != "zero":
        identity["pad_mode"] = args.pad_mode
    step = attempt = 0
    adversarial = False
    if resume.is_file():
        saved = torch.load(resume, map_location=primary.device, weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("V6.0 checkpoint and input manifest disagree")
        apply_adapter_state(layers, saved["lora"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        discriminator.load_state_dict(saved["discriminator"])
        disc_opt.load_state_dict(saved["disc_opt"])
        step, attempt, adversarial = saved["step"], saved["attempt"], saved["adversarial"]
    rng = random.Random(SEED + 81)
    validate_groups = {"seen": rng.sample(splits["val"], min(24, len(splits["val"]))),
                       "unseen": splits["unseen_eval"]}
    until = updates if args.max_updates is None else min(updates, step + args.max_updates)
    while step < until:
        attempt += 1
        if attempt > 2 * updates:
            raise RuntimeError("Exceeded V6.0 mixed-precision overflow budget")
        runtime = secondary if step % 4 == 3 else primary
        rng = random.Random(SEED ^ attempt * 7919)
        warm = step % 5 == 4
        index = rng.choice(sorted(refresh_rows)) if warm else rng.randrange(len(train_rows))
        row = train_rows[index]
        garment(runtime, args.garments, row)
        source, target, pose, masks, noise = load_pair(args.archive, row, runtime)
        condition = runtime.tensor([source])
        warm_frame = warm_initial(args.archive, train_rows[refresh_rows[index]], row, source, runtime) if warm else None
        progress = schedule_time(runtime, step, 0, rng)
        latent = torch.lerp(noise.float(), target, progress[:, None, None, None]).to(runtime.dtype)
        velocity = runtime.velocity(latent, progress.to(runtime.dtype), condition, pose).float()
        predicted = unroll(runtime, noise, condition, pose, 3, warm_frame)
        region = active_slice(row, runtime.shape)
        mse = F.mse_loss(velocity, target - noise.float())
        loss = mse + image_loss(predicted[region], target[region], masks[region], metric)
        if adversarial:
            fake, real, context = (F.interpolate(item[region].float(), (192, 192), mode="bilinear", align_corners=False)
                                   for item in (predicted, target, condition))
            discriminator.train().requires_grad_(True)
            real_scores = discriminator(real, context)
            fake_scores = discriminator(fake.detach(), context)
            disc_loss = sum(F.softplus(-r).mean() + F.softplus(f).mean()
                            for r, f in zip(real_scores, fake_scores, strict=True))
            disc_opt.zero_grad(set_to_none=True)
            disc_loss.backward()
            disc_opt.step()
            discriminator.eval().requires_grad_(False)
            loss = loss + .05 * sum(F.softplus(-score).mean() for score in discriminator(fake, context))
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Invalid distillation loss at {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=not scaler.is_enabled())
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            continue
        scheduler.step()
        step += 1
        append_record(logs / "distill-history.jsonl", {"step": step, "loss": float(loss.detach()),
                      "shape": runtime.shape, "warm_refresh": warm, "adversarial": adversarial})
        if step % 25 == 0 or step <= 4:
            print(f"V6.0 distill {step}/{updates} loss={float(loss.detach()):.5f}", flush=True)
        if step % 500 == 0 or step == until:
            state = adapter_state(layers)
            metadata = {"base_sha256": BASE_SHA256, "noise_version": NOISE_VERSION, "rank": "32",
                        "alpha": "32", "steps": "3", "guidance": "1.0", "agnostic_mode": "v53", "pad_mode": args.pad_mode,
                        "release": "v60", "global_step": str(step), "serving_shape": "x".join(map(str, shape)),
                        "pairs_sha256": identity["pairs_sha256"]}
            model = check / f"fashn-v60-step-{step:05d}.safetensors"
            staging = model.with_suffix(".tmp")
            save_file(state, str(staging), metadata=metadata)
            staging.replace(model)
            del predicted, velocity, loss, latent
            optimizer.zero_grad(set_to_none=True)
            result = validate(args, primary, validate_groups, metric, step)
            if step == 3000:
                before = json.loads((args.archive / "evaluations/validation-02500.json").read_text())["unseen"]["lpips"]
                unseen_lpips, seen_lpips = result["unseen"]["lpips"], result["seen"]["lpips"]
                adversarial = unseen_lpips > 1.15 * seen_lpips and unseen_lpips >= .98 * before
            result["adversarial_for_next_checkpoint"] = adversarial
            write_json(args.archive / "evaluations" / f"validation-{step:05d}.json", result)
            save_atomic(resume, {"identity": identity, "step": step, "attempt": attempt, "lora": state,
                                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                 "scaler": scaler.state_dict(), "adversarial": adversarial,
                                 "discriminator": discriminator.state_dict(), "disc_opt": disc_opt.state_dict()})
            print(f"V6.0 checkpoint {step}: {result}", flush=True)
            if step == updates:
                final = check / "fashn_v15_fast_lora_v60.safetensors"
                stage = final.with_suffix(".tmp")
                save_file(state, str(stage), metadata=metadata)
                stage.replace(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("archive", "weights", "source", "garments", "step1250"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pad-mode", choices=("zero", "white_replicate"), default="zero")
    parser.add_argument("--max-updates", type=int)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train(parser.parse_args())
