"""Rank-32 guidance and few-step rectified-flow distillation for FASHN VTON 1.5."""
from pathlib import Path
import json
from time import perf_counter

import lpips
import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from skimage.metrics import structural_similarity
import torch
from torch import nn
from torch.nn import functional as F

from training.archive import SEED, read_lines, sha256, write_json
from training.fashn_v15 import BASE_SHA256, NATIVE, NOISE_VERSION, FashnV15, pack_noise
from training.train_student import psnr, save_atomic, weighted_mean
from training.teacher_clothing_qc import excluded_pairs


RANK = 32
ALPHA = 32
STEPS = 2500
MIN_REAL = 950
FAST_LORA = "fashn_v15_fast_lora.safetensors"


class LoRALinear(nn.Module):
    def __init__(self, linear, rank=RANK, alpha=ALPHA):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.scale = alpha / rank
        weights = linear.weight
        self.down = nn.Parameter(torch.empty(rank, linear.in_features, device=weights.device, dtype=torch.float32))
        self.up = nn.Parameter(torch.zeros(linear.out_features, rank, device=weights.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down, a=5**.5)

    def forward(self, source):
        residual = F.linear(F.linear(source, self.down.to(source.dtype)), self.up.to(source.dtype))
        return self.base(source) + self.scale * residual

    @torch.no_grad()
    def merged(self):
        weight = self.base.weight
        update = self.up @ self.down
        weight.copy_((weight.float() + self.scale * update).to(weight.dtype))
        return self.base


def adapter_target(name):
    if not name.startswith(("x_patch_mixer.", "double_blocks.", "single_blocks.")):
        return False
    fields = name.split(".")
    return fields[-1] in ("qkv", "proj", "linear1", "linear2") or fields[-2].endswith("_mlp")


def adapters(model, rank=RANK, alpha=ALPHA):
    layers = {}
    for name, linear in list(model.named_modules()):
        if not isinstance(linear, nn.Linear) or not adapter_target(name):
            continue
        target, key = name.rsplit(".", 1)
        block = model.get_submodule(target)
        wrapper = LoRALinear(linear, rank, alpha)
        setattr(block, key, wrapper)
        layers[name] = wrapper
    if not layers:
        raise ValueError("No compatible FASHN attention or feed-forward adapters")
    return layers


def adapter_state(layers):
    return {f"{name}.{suffix}": getattr(layer, suffix).detach().to("cpu", copy=True).contiguous()
            for name, layer in layers.items() for suffix in ("down", "up")}


@torch.no_grad()
def apply_adapter_state(layers, state):
    for name, layer in layers.items():
        layer.up.copy_(state[f"{name}.up"])
        layer.down.copy_(state[f"{name}.down"])


@torch.no_grad()
def load_lora(model, file, *, merge):
    with safe_open(file, framework="pt") as weights:
        config = weights.metadata() or {}
    if config.get("base_sha256") != BASE_SHA256:
        raise ValueError("Fast-LoRA base checkpoint SHA-256 mismatch")
    layers = adapters(model, int(config["rank"]), int(config["alpha"]))
    state = load_file(file)
    if set(state) != {f"{name}.{tag}" for name in layers for tag in ("up", "down")}:
        raise ValueError("LoRA keys do not match the pinned FASHN attention and MLP layers")
    apply_adapter_state(layers, state)
    for name, layer in layers.items():
        if merge:
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, layer.merged())
    return config


def open_image(path, mode):
    with Image.open(path) as photo:
        return np.asarray(photo.convert(mode))


class DeterministicPairs(torch.utils.data.Dataset):
    def __init__(self, archive, split):
        all_rows = read_lines(archive / "datasets/dataset_manifest_v31_real.jsonl")
        excluded = excluded_pairs(archive)
        self.rows = [r for r in all_rows if r["split"] == split and r["accepted"] and r["sample_id"] not in excluded
                     and r["source_kind"] == "licensed_photo" and r.get("diffusion_steps") == 20
                     and r.get("noise_version") == NOISE_VERSION and r.get("guidance") == 1.5]
        self.archive = archive

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        crop_seed = None
        if isinstance(index, tuple):
            index, crop_seed = index
        row = self.rows[index]
        folder = self.archive / row["pair"]
        person = open_image(folder / row["person_name"], "RGB")
        target = open_image(folder / "teacher.png", "RGB")
        condition = open_image(folder / "fashn_pose.png", "L")[..., None]
        fabric = open_image(folder / "fabric.png", "L")
        ink = open_image(folder / "logo.png", "L")
        weight = (fabric / 255 + 2 * ink / 255)[None].astype(np.float32)
        if person.shape[:2] != NATIVE:
            raise ValueError(f"Deterministic pair resolution mismatch for {row['sample_id']}")
        if crop_seed is not None:
            person, target, condition, weight = self.closeup(folder, person, target, condition, weight, crop_seed)
        return person.copy(), target.copy(), condition.copy(), weight, row["seed"]

    @staticmethod
    def closeup(folder, person, target, condition, weight, seed):
        import random
        import cv2

        from training.dataset_v30 import LANDSCAPE, camera_frame, chin_only_window, warp_image
        from training.fashn_v15 import fit_canvas

        points = np.load(folder / "pose33.npy", allow_pickle=False)
        if chin_only_window(points, person.shape[:2], random.Random(seed)) is None:
            return person, target, condition, weight
        inv, _ = camera_frame(person, points, LANDSCAPE, 0, random.Random(seed), chin_only=True)
        person, target = (fit_canvas(warp_image(image, inv, LANDSCAPE), NATIVE)[0]
                          for image in (person, target))
        condition, weight = (fit_canvas(warp_image(image, inv, LANDSCAPE, is_mask=True), NATIVE,
                                       border=cv2.BORDER_CONSTANT)[0]
                            for image in (condition[..., 0], weight[0]))
        return person, target, condition[..., None], weight[None]


def move_batch(runtime, batch):
    person, target, pose, weight, seed = batch
    destination = runtime.device
    arrays = [value.permute(0, 3, 1, 2).to(destination, dtype=torch.float32).div_(127.5).sub_(1)
              for value in (person, target, pose)]
    noise = pack_noise(seed.tolist(), runtime.shape, destination, runtime.dtype)
    return arrays[0].to(runtime.dtype), arrays[1], arrays[2].to(runtime.dtype), weight.to(destination), noise


@torch.inference_mode()
def validate(runtime, examples, distance, steps):
    psnr_values, ssim_values, lpips_values = [], [], []
    for raw in torch.utils.data.DataLoader(examples, batch_size=1):
        source, target, pose, _, noise = move_batch(runtime, raw)
        pred = runtime.euler(noise, source, pose, steps, guidance=1.).float().clamp(-1, 1)
        psnr_values.extend(psnr((pred + 1) / 2, (target + 1) / 2).tolist())
        lpips_values.extend(distance(pred, target).flatten().tolist())
        p, q = (array[0].permute(1, 2, 0).cpu().numpy() for array in (pred, target))
        ssim_values.append(structural_similarity(p, q, data_range=2., channel_axis=2))
    return {"samples": len(psnr_values), "psnr": float(np.mean(psnr_values)),
            "ssim": float(np.mean(ssim_values)), "lpips": float(np.mean(lpips_values)), "steps": steps}


def acceptance_rank(score):
    ratios = (score["psnr"] / 28.5, score["ssim"] / .92, .055 / max(1e-6, score["lpips"]))
    return min(ratios) >= 1., min(ratios), -score["lpips"], score["psnr"]


def train(archive, weights, publish, updates=STEPS, *, closeup_augmentation=False):
    training = DeterministicPairs(archive, "train")
    validation = DeterministicPairs(archive, "val")
    if len(training) < MIN_REAL or not len(validation):
        raise ValueError(f"V4 LoRA requires {MIN_REAL} deterministic real training pairs and validation: "
                         f"found {len(training)} train / {len(validation)} val")
    if sha256(Path(weights) / "model.safetensors") != BASE_SHA256:
        raise ValueError("Unexpected FASHN base model checksum")
    from training.teacher_factory import GARMENT
    with Image.open(GARMENT) as raw:
        garment = Image.new("RGB", raw.size, "white")
        garment.paste(raw, mask=raw.getchannel("A"))
    torch.manual_seed(SEED)
    runtime = FashnV15(weights, garment, "cuda", load_pose_detector=False)
    runtime.checkpoint_blocks = True
    layers = adapters(runtime.core)
    trainable = [value for selection in layers.values() for value in (selection.up, selection.down)]
    optimizer = torch.optim.AdamW(trainable, lr=8e-5, fused=True, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=runtime.dtype == torch.float16)
    measure = lpips.LPIPS(net="alex").eval().requires_grad_(False).to(runtime.device)
    folder = archive / "checkpoints"
    logs = archive / "training_logs"
    folder.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    hist = logs / "fashn_fast_lora_metrics.jsonl"
    state_path = folder / "fashn_fast_lora_resume.pt"
    best_file = folder / FAST_LORA
    best_rank, best_weight_step, start = (False, -1., -1., -1.), 0, 1
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        apply_adapter_state(layers, saved["lora"])
        optimizer.load_state_dict(saved["optimizer"])
        original_end = saved.get("trajectory_end", saved["schedule"]["T_max"])
        if closeup_augmentation and saved["step"] == original_end < updates:
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] = 1.5e-5
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=updates - original_end, eta_min=5e-6)
        else:
            schedule.load_state_dict(saved["schedule"])
        if scaler.is_enabled() and saved.get("scaler"):
            scaler.load_state_dict(saved["scaler"])
        best_rank = saved.get("best_rank", best_rank)
        best_weight_step = saved.get("best_weight_step", 0)
        start = saved["step"] + 1
    generator = torch.Generator().manual_seed(SEED ^ 8873)
    timesteps = torch.Generator(device=runtime.device)
    order = torch.randperm(len(training), generator=generator).tolist()
    probe = torch.utils.data.Subset(validation, range(min(24, len(validation))))
    t0 = perf_counter()
    with hist.open("a", encoding="utf-8", buffering=1) as stream:
        for step in range(start, updates + 1):
            timesteps.manual_seed(SEED ^ (step * 7919))
            optimizer.zero_grad(set_to_none=True)
            losses, flow_losses, unrolled_losses = [], [], []
            for offset in range(2):
                index = order[(2 * (step - 1) + offset) % len(order)]
                # Expose one sample in four to real webcam framing without a new Teacher pass.
                augment = closeup_augmentation and step % 2 == 0 and offset == 0
                sample = training[(index, SEED ^ (step * 7919)) if augment else index]
                person, target, pose, weight, noise = move_batch(runtime, torch.utils.data.default_collate([sample]))
                # The production schedule starts at noise t=0 and ends at clean t=1.
                progress = torch.rand((len(person),), device=runtime.device, generator=timesteps).clamp(.01, .99)
                path = torch.lerp(noise.float(), target, progress[:, None, None, None]).to(runtime.dtype)
                prediction = runtime.velocity(path, progress.to(runtime.dtype), person, pose).float()
                flow = F.mse_loss(prediction, target - noise.float())
                unrolled = None
                if step % 4 == 0:
                    pred = runtime.euler(noise, person, pose, 3 if step % 8 == 0 else 4).float().clamp(-1, 1)
                    unrolled = (F.l1_loss(pred, target) + .35 * measure(pred, target).mean()
                                + 2.5 * weighted_mean((pred - target).abs(), weight))
                total = flow if unrolled is None else flow + unrolled
                if not torch.isfinite(total).item():
                    raise FloatingPointError(f"Nonfinite Fast-LoRA loss at step {step}")
                scaler.scale(total * .5).backward()
                losses.append(float(total.detach()))
                flow_losses.append(float(flow.detach()))
                if unrolled is not None:
                    unrolled_losses.append(float(unrolled.detach()))
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=not scaler.is_enabled())
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updated = scaler.get_scale() >= scale
            if updated:
                schedule.step()
            stream.write(json.dumps({"event": "step",
                                     "step": step, "loss": float(np.mean(losses)),
                                     "reflow": float(np.mean(flow_losses)),
                                     "unrolled": float(np.mean(unrolled_losses)) if unrolled_losses else None,
                                     "optimizer_updated": updated},
                                    allow_nan=False) + "\n")
            if step in (1, 4, 10) or step % 50 == 0:
                print(f"Fast-LoRA step {step}/{updates} · loss={float(np.mean(losses)):.5f}", flush=True)
            validate_now = step % 250 == 0 or step == updates
            if validate_now:
                validation_data = validation if step == updates or closeup_augmentation else probe
                evaluations = [validate(runtime, validation_data, measure, n) for n in (3, 4)]
                value = adapter_state(layers)
                picked = max(evaluations, key=acceptance_rank)
                weight_step = step
                selected = value
                if step == updates and best_file.is_file() and best_weight_step != step:
                    previous = load_file(best_file)
                    apply_adapter_state(layers, previous)
                    earlier = [validate(runtime, validation, measure, n) for n in (3, 4)]
                    evaluations += [{**item, "weight_step": best_weight_step} for item in earlier]
                    earlier_best = max(earlier, key=acceptance_rank)
                    if acceptance_rank(earlier_best) > acceptance_rank(picked):
                        picked, weight_step, selected = earlier_best, best_weight_step, previous
                    apply_adapter_state(layers, value)
                rank = acceptance_rank(picked)
                receipt = {"step": step, "candidate_weight_step": weight_step, "candidate": picked, "evaluations": evaluations,
                           "elapsed_seconds": perf_counter() - t0, "real_pairs": len(training),
                           "gate_passed": rank[0]}
                write_json(logs / "fashn_fast_lora_validation.json", receipt)
                if rank > best_rank or step == updates:
                    best_rank, best_weight_step = rank, weight_step
                    temporary = folder / f"{FAST_LORA}.tmp"
                    save_file(selected, str(temporary), metadata={"architecture": "FASHN-VTON-1.5-Fast-LoRA",
                               "base_sha256": BASE_SHA256, "rank": str(RANK), "alpha": str(ALPHA),
                               "guidance": "1.0", "steps": str(picked["steps"]), "noise_version": NOISE_VERSION,
                               "training_weight_step": str(weight_step)})
                    temporary.replace(best_file)
            if validate_now or step in (4, 25) or step % 50 == 0:
                if not validate_now:
                    value = adapter_state(layers)
                save_atomic(state_path, {"step": step, "best_rank": best_rank, "best_weight_step": best_weight_step, "lora": value,
                                         "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                                         "scaler": scaler.state_dict(), "trajectory_end": updates})
                publish(f"Archive FASHN Fast-LoRA step {step}/{updates}")
    return best_rank
