"""V2.0 student training with grouped holdouts, webcam crops and protected seams."""
from copy import deepcopy
import json
import math
import os
import random

import lpips
import numpy as np
from PIL import Image
from safetensors.torch import save_file
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from training.archive import SEED, append_record, read_lines, write_json
from training.coordinates import canonical_garment, canonical_garment_anchors
from training.flow_v20 import FLOW_KIND
from training.pf_warp_tryon_model import PFWarpTryOnV20, fuse_student_for_inference, second_order_flow_smoothness
from training.pose_and_losses import GradientEdgeLoss, MultiScalePatchDiscriminator, jacobian_folding_loss
from training.source_pool import CG, PHOTO
from training.teacher_factory import GARMENT
from training.train_student import (
    PhaseBCosineSchedule, checkpoint, curves, logo_uv, psnr, save_atomic, strip, update_ema, weighted_mean,
)

CONFIG = {"flow_base_ch": 32, "gen_base_ch": 48, "flow_divisor": 2}
PHASES = (("A", 15), ("B", 65))
WEIGHT = "pf_warptryon_v20_m5_fp16.safetensors"


class TeacherPairs(Dataset):
    def __init__(self, archive, split):
        rows = read_lines(archive / "datasets/dataset_manifest.jsonl")
        identities = {}
        for row in rows:
            key = row.get("job_id", row["identity"])
            if identities.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Source identity crosses splits: {key}")
        current = [row for row in rows if row["split"] == split and row["accepted"]]
        photos = [row for row in current if row["source_kind"] in PHOTO | {FLOW_KIND}]
        cg = [row for row in current if row["source_kind"] == CG and row.get("camera_projection") == "PERSP"]
        cg.sort(key=lambda row: (row["sample_id"].rsplit("_", 1)[-1], row["sample_id"]))
        self.training = split == "train"
        self.archive = archive
        self.photos = len(photos)
        if self.training:
            cg = cg[:(len(photos) * 15) // 85]
        self.samples = photos + cg
        if not self.samples:
            raise ValueError(f"No valid V2.0 samples in {split}")

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def read(folder, name):
        with Image.open(folder / f"{name}.png") as source:
            pixels = np.array(source, copy=True)
        if pixels.ndim == 2:
            pixels = pixels[:, :, None]
        return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)

    def __getitem__(self, index):
        sample = self.samples[index]
        name = sample["sample_id"]
        folder = self.archive / "datasets/teacher_pairs" / name
        truth = self.archive.parent / "datasets/teacher_pairs" / name if sample.get("truth_reused_from") else folder
        points = torch.from_numpy(np.load(folder / "pose33.npy", allow_pickle=False))
        person, teacher = self.read(truth, "person"), self.read(truth, "teacher")
        change, fabric = self.read(folder, "change"), self.read(folder, "fabric")
        if self.training:
            if random.random() < .75:
                combined = torch.cat((person, teacher, change, fabric), dim=0)
                h, w = person.shape[-2:]
                scale = random.uniform(.58, 1.)
                cw, ch = round(w * scale), round(h * scale)
                middle = points[11:13, :2].mean(0)
                left = round(float(middle[0]) * w - cw * (.5 + random.uniform(-.08, .08)))
                top = round(float(middle[1]) * h - ch * (.36 + random.uniform(-.075, .075)))
                left, top = min(w - cw, max(0, left)), min(h - ch, max(0, top))
                combined = F.interpolate(combined[None, :, top:top + ch, left:left + cw],
                                         size=(h, w), mode="bilinear", align_corners=False)[0]
                person, teacher, change, fabric = combined.split((3, 3, 1, 1), dim=0)
                points[:, 0] = (points[:, 0] * w - left) / cw
                points[:, 1] = (points[:, 1] * h - top) / ch
                points[:, 2] *= w / cw
            if random.random() < .35 or points[23:25, 1].amax().item() > .98:
                points[23:25, 3] = .02
            light, gamma = random.uniform(.87, 1.13), random.uniform(.91, 1.09)
            person = (person.pow(gamma) * light).clamp(0, 1)
            teacher = (teacher.pow(gamma) * light).clamp(0, 1)
        return person, points, teacher, change, fabric


def teacher_logo_mask(target, fabric):
    r, g, b = target.unbind(dim=1)
    orange = (r > .38) & (r > g * 1.25) & (g > b * 1.17)
    return F.max_pool2d(orange[:, None].float(), 5, 1, 2) * fabric


def jitter_loss_v20(ema, person, points, garment, anchors, prediction):
    batch, _, height, width = person.shape
    translation = (torch.rand(batch, 2, device=person.device) * 2 - 1) * person.new_tensor([6 / width, 6 / height])
    angle = (torch.rand(batch, device=person.device) * 2 - 1) * math.radians(1.5)
    cos, sin = angle.cos(), angle.sin()
    forward = torch.stack((cos, -sin * height / width, sin * width / height, cos), dim=1).view(batch, 2, 2)
    inverse = torch.stack((cos, sin * height / width, -sin * width / height, cos), dim=1).view(batch, 2, 2)
    matrix = torch.cat((forward, translation[..., None]), dim=2)
    grid = F.affine_grid(matrix, person.shape, align_corners=False)
    xy = points[..., :2] * 2 - 1 - translation[:, None]
    moved_points = torch.cat(((torch.bmm(xy, inverse.transpose(1, 2)) + 1) * .5, points[..., 2:]), dim=-1)

    def move(value):
        return F.grid_sample(value, grid, padding_mode="border", align_corners=False)

    with torch.no_grad():
        moved_target = ema(move(person), moved_points, garment, anchors)["output_rgb"]
    return F.l1_loss(move(prediction), moved_target)


def flow_terms(out, target, fabric, garment_logo):
    warped_logo = F.grid_sample(garment_logo, out["sample_grid"], align_corners=False).float()
    desired_logo = teacher_logo_mask(target, fabric)
    # Express BCE in logits so CUDA autocast keeps a stable FP32 backward.
    bce = F.binary_cross_entropy_with_logits(torch.logit(warped_logo.clamp(1e-4, 1 - 1e-4)), desired_logo)
    union = warped_logo.detach().maximum(desired_logo)
    delta = out["flow"].float()
    return union, bce, delta.abs().mean(), jacobian_folding_loss(out["sample_grid"]), second_order_flow_smoothness(delta)


def phase_a(out, target, fabric, garment_logo):
    union, bce, delta, jacobian, smooth = flow_terms(out, target, fabric, garment_logo)
    diff = (out["warped_rgb"] - target).abs()
    return {
        "warp_l1": weighted_mean(diff, fabric),
        "logo_bce": bce,
        "logo_l1": 4 * weighted_mean(diff, union),
        "alpha": F.l1_loss(out["warped_alpha"], fabric)
                  + .25 * F.binary_cross_entropy_with_logits(out["vis_logits"].float(), fabric),
        "flow_reg": .12 * delta + .5 * jacobian + .25 * smooth,
    }


def phase_b(out, target, change, fabric, garment_logo, person, gradient, perceptual):
    union, bce, delta, jacobian, smooth = flow_terms(out, target, fabric, garment_logo)
    image = out["output_rgb"]
    boundary = F.max_pool2d(change, 15, 1, 7)
    return {
        "l1": F.l1_loss(image, target) + 1.5 * weighted_mean((out["inner_rgb"] - target).abs(), boundary),
        "logo": 4.5 * weighted_mean((image - target).abs(), union) + .5 * bce,
        "grad": gradient(image, target, 1 + 3 * union),
        "lpips": .30 * perceptual(image * 2 - 1, target * 2 - 1).mean(),
        "masks": .60 * F.binary_cross_entropy_with_logits(out["alpha_roi_logits"].float(), change)
                 + .40 * F.binary_cross_entropy_with_logits(out["alpha_comp_logits"].float(), fabric)
                 + 2 * weighted_mean(out["alpha_roi"], out["head_keepout"]),
        "identity": weighted_mean((image - person).abs(), 1 - boundary),
        "flow_reg": .08 * delta + .40 * jacobian + .20 * smooth,
    }


@torch.inference_mode()
def evaluate(model, loader, perceptual, garment, anchors, phase, path):
    model.eval()
    totals = {"psnr": [], "ssim": [], "lpips": [], "roi_mae": []}
    for index, (person, points, target, mask, _) in enumerate(loader):
        person, points, target, mask = [item.to(garment.device, non_blocking=True) for item in (person, points, target, mask)]
        out = model(person, points, garment.expand(len(person), -1, -1, -1), anchors, flow_only=phase == "A")
        prediction = out["output_rgb"]
        totals["psnr"].extend(psnr(prediction, target).tolist())
        totals["lpips"].extend(perceptual(2 * prediction - 1, 2 * target - 1).flatten().tolist())
        totals["roi_mae"].append(float(weighted_mean((prediction - target).abs(), mask)))
        for pred, truth in zip(prediction, target, strict=True):
            a = pred.permute(1, 2, 0).cpu().numpy()
            b = truth.permute(1, 2, 0).cpu().numpy()
            totals["ssim"].append(float(structural_similarity(a, b, data_range=1., channel_axis=-1)))
        if index == 0:
            flow = torch.cat((out["flow"] * 1.5 + .5, torch.full_like(mask, .45)), dim=1)
            strip(path, [("Input", person), ("Residual flow", flow), ("Warp", out["warped_rgb"]),
                         ("Shading", out["shading"] / 1.5), ("Alpha ROI", out["alpha_roi"]),
                         ("Prediction", prediction), ("Teacher", target)])
    return {key: float(np.mean(values)) for key, values in totals.items()}


def export_m5(archive, model, garment, anchors):
    cpu = deepcopy(model).float().cpu().eval()
    network = fuse_student_for_inference(cpu)
    with torch.inference_mode():
        cloth = F.interpolate(garment.cpu(), size=(96, 64), mode="bilinear", align_corners=False)
        points = torch.zeros(1, 33, 4)
        points[0, 0] = torch.tensor([.5, .21, 0, .95])
        points[0, 11] = torch.tensor([.71, .42, 0, .95])
        points[0, 12] = torch.tensor([.29, .42, 0, .95])
        sample = (torch.rand(1, 3, 96, 64), points, cloth, anchors.cpu())
        max_error = (network(*sample)["output_rgb"] - cpu(*sample)["output_rgb"]).abs().max().item()
    if max_error > 1e-5:
        raise RuntimeError(f"V2.0 Conv-BN fusion drift: {max_error}")
    path = archive / "checkpoints" / WEIGHT
    temporary = path.with_suffix(".safetensors.tmp")
    save_file({key: item.half().contiguous() for key, item in network.state_dict().items()}, temporary, metadata={
        "format": "pfwarp-fused-v20", "model_config": json.dumps(CONFIG),
        "layout": "contiguous", "fp32_fusion_max_abs_error": str(max_error),
    })
    os.replace(temporary, path)


def train(archive, batch_size, workers, on_epoch=None):
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    logs, checkpoints = archive / "training_logs", archive / "checkpoints"
    grids = logs / "epoch_progression"
    grids.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    train_data, val_data = TeacherPairs(archive, "train"), TeacherPairs(archive, "val")
    write_json(logs / "training_split_v20.json", {
        "train": len(train_data), "val": len(val_data), "train_photo": train_data.photos,
        "train_perspective_cg": len(train_data) - train_data.photos,
        "train_groups": sorted({row["identity"] for row in train_data.samples}),
        "val_groups": sorted({row["identity"] for row in val_data.samples}),
    })
    options = {"batch_size": batch_size, "num_workers": workers, "pin_memory": True}
    batches = DataLoader(train_data, shuffle=True, **options)
    validation = DataLoader(val_data, **options)
    student = PFWarpTryOnV20(**CONFIG).to(device, memory_format=torch.channels_last)
    ema = deepcopy(student).eval().requires_grad_(False)
    disc = MultiScalePatchDiscriminator().to(device)
    perceptual = lpips.LPIPS(net="vgg").eval().requires_grad_(False).to(device)
    gradient = GradientEdgeLoss()
    d_opt = torch.optim.AdamW(disc.parameters(), lr=1e-4, betas=(.5, .99))

    with Image.open(GARMENT) as image:
        canonical = canonical_garment(image)
    garment = torch.from_numpy(np.array(canonical)).to(device).permute(2, 0, 1)[None].float().div_(255)
    anchors = torch.from_numpy(canonical_garment_anchors(canonical)).to(device)
    logo = logo_uv(garment)
    latest, history = checkpoints / "latest.pt", logs / "metrics_history.jsonl"
    state = torch.load(latest, map_location="cpu", weights_only=False) if latest.exists() else None
    best = -math.inf
    if state:
        if state["model_config"] != CONFIG:
            raise RuntimeError("V2.0 checkpoint config changed")
        student.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        disc.load_state_dict(state["discriminator"])
        d_opt.load_state_dict(state["disc_optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        best = state["best"]
    for phase, total in PHASES:
        if state and phase < state["phase"]:
            continue
        first = state["epoch"] + 1 if state and phase == state["phase"] else 1
        if first > total:
            continue
        student.generator.requires_grad_(phase == "B")
        groups = [{"params": student.flow_net.parameters(), "lr": 2e-4 if phase == "A" else 5e-5}]
        if phase == "B":
            groups.append({"params": student.generator.parameters(), "lr": 2e-4})
        opt = torch.optim.AdamW(groups, betas=(.9, .99))
        schedule = PhaseBCosineSchedule(opt, T_max=total - 1, eta_min=1e-5) if phase == "B" else None
        if state and phase == state["phase"]:
            opt.load_state_dict(state["optimizer"])
            if schedule:
                schedule.load_state_dict(state["scheduler"])
        for epoch in range(first, total + 1):
            student.train()
            values = []
            learning_rates = [group["lr"] for group in opt.param_groups]
            for step, batch in enumerate(batches, 1):
                person, points, target, change, fabric = [value.to(device, non_blocking=True) for value in batch]
                person = person.contiguous(memory_format=torch.channels_last)
                cloth = garment.expand(len(person), -1, -1, -1)
                garment_logo = logo.expand(len(person), -1, -1, -1)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = student(person, points, cloth, anchors, flow_only=phase == "A")
                    if phase == "A":
                        terms = phase_a(out, target, fabric, garment_logo)
                    else:
                        terms = phase_b(out, target, change, fabric, garment_logo, person, gradient, perceptual)
                        terms["temporal"] = .25 * jitter_loss_v20(ema, person, points, cloth, anchors, out["output_rgb"])
                    if phase == "B" and epoch > 20:
                        disc.train().requires_grad_(True)
                        d_opt.zero_grad(set_to_none=True)
                        real, fake = disc(target, person), disc(out["output_rgb"].detach(), person)
                        d_loss = sum(F.relu(1-r).mean() + F.relu(1+f).mean()
                                     for r, f in zip(real, fake, strict=True)) / len(real)
                        d_loss.backward()
                        d_opt.step()
                        disc.eval().requires_grad_(False)
                        terms["gan"] = -.02 * sum(score.mean() for score in disc(out["output_rgb"], person)) / len(real)
                    loss = sum(terms.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite V2.0 loss in phase {phase} epoch {epoch} step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 5)
                opt.step()
                update_ema(ema, student)
                values.append(float(loss.detach()))
                append_record(history, {"event": "step", "phase": phase, "epoch": epoch, "step": step,
                                        "loss": values[-1], **{key: float(x.detach()) for key, x in terms.items()}})
                if step == 1 or step % 20 == 0:
                    print(f"V2.0 Phase {phase} epoch {epoch}/{total} step {step}/{len(batches)} · {values[-1]:.5f}", flush=True)
            val = evaluate(ema, validation, perceptual, garment, anchors, phase, grids / f"phase{phase}_{epoch:03}.jpg")
            mean = float(np.mean(values))
            append_record(history, {"event": "epoch", "phase": phase, "epoch": epoch, "mean_loss": mean,
                                    "learning_rates": learning_rates, "validation": val})
            score = val["psnr"] + 20 * val["ssim"] - 35 * val["lpips"]
            improved = phase == "B" and score > best
            if improved:
                best = score
            if schedule and epoch < total:
                schedule.step()
            current = checkpoint(student, ema, disc, opt, d_opt, schedule, epoch, phase, best, CONFIG)
            save_atomic(latest, current)
            if phase == "A" and epoch == total:
                save_atomic(checkpoints / "phaseA_flow_warmup_last.pt", current)
            if phase == "B" and (epoch % 20 == 0 or epoch == total):
                save_atomic(checkpoints / f"phaseB_epoch_{epoch:03}.pt", current)
            if improved:
                save_atomic(checkpoints / "pf_warptryon_best_ema.pt", current)
                write_json(logs / "best_validation.json", {"phase": phase, "epoch": epoch, **val})
            if epoch % 5 == 0 or epoch == total:
                curves(logs / "loss_curves.png", history)
            print(f"V2.0 Phase {phase} epoch {epoch}/{total} · PSNR {val['psnr']:.3f} · "
                  f"SSIM {val['ssim']:.4f} · LPIPS {val['lpips']:.4f}", flush=True)
            if on_epoch:
                on_epoch(phase, epoch)
    winner = torch.load(checkpoints / "pf_warptryon_best_ema.pt", map_location="cpu", weights_only=False)
    ema.load_state_dict(winner["ema"])
    export_m5(archive, ema, garment, anchors)
