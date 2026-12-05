"""Two-stage supervised distillation of PF-WarpTryOn-Lite."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random

import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from safetensors.torch import save_file
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from training.archive import SEED, append_record, read_lines, write_json
from training.pf_warp_tryon_model import (
    PFWarpTryOnLite, fuse_student_for_inference, second_order_flow_smoothness, warp_with_flow,
)
from training.pose_and_losses import GradientEdgeLoss, MultiScalePatchDiscriminator
from training.teacher_factory import valid_archive
from training.source_pool import CG, PHOTO

MODEL_CONFIG = {"flow_base_ch": 32, "gen_base_ch": 48, "flow_divisor": 2, "generator_divisor": 2}


class TeacherPairs(Dataset):
    def __init__(self, archive, split):
        manifest = read_lines(archive / "datasets/dataset_manifest.jsonl")
        accepted = {row["sample_id"]: row for row in manifest
                    if row["split"] == split and row["accepted"]}
        photos = [row for row in accepted.values() if row.get("source_kind") in PHOTO]
        cg = [row for row in accepted.values()
              if row.get("source_kind") == CG and row.get("camera_projection") == "PERSP"]
        cg.sort(key=lambda row: (row["sample_id"].rsplit("_", 1)[-1], row["sample_id"]))
        self.samples = [archive / "datasets/teacher_pairs" / row["sample_id"]
                        for row in photos + cg[:len(photos) * 3 // 7]]
        if not self.samples:
            raise ValueError(f"No QC-accepted {split} data")
        self.training = split == "train"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        folder = self.samples[index]

        def read(name):
            with Image.open(folder / f"{name}.png") as frame:
                pixels = np.array(frame, copy=True)
            if pixels.ndim == 2:
                pixels = pixels[:,:,None]
            return torch.from_numpy(pixels).permute(2,0,1).float() / 255

        with np.load(folder / "pose9.npz") as saved:
            pose = torch.from_numpy(saved["pose"].astype(np.float32))
        person, teacher = read("person"), read("teacher")
        if self.training:
            light = random.uniform(.87, 1.13)
            gamma = random.uniform(.91, 1.09)
            person = (person.pow(gamma) * light).clamp(0, 1)
            teacher = (teacher.pow(gamma) * light).clamp(0, 1)
        return person, pose, read("garment"), teacher, read("change"), read("fabric")


def logo_uv(garment):
    r, g, b, a = garment.unbind(dim=1)
    # This SKU has a rust-orange mark on otherwise gray fabric.
    orange = (r > .38) & (r > g * 1.25) & (g > b * 1.17) & (a > .6)
    return F.max_pool2d(orange[:,None].float(), 7, 1, 3)


def weighted_mean(value, weights):
    return (value * weights).sum() / (weights.sum() * value.shape[1]).clamp_min(1)


def jitter_loss(ema, person, pose, garment, prediction):
    batch, _, height, width = person.shape
    translation = (torch.rand(batch,2,device=person.device) * 2 - 1) * person.new_tensor([6/width,6/height])
    angle = (torch.rand(batch,device=person.device) * 2 - 1) * math.radians(1.5)
    cos, sin = angle.cos(), angle.sin()
    matrix = torch.stack((cos, -sin*height/width, translation[:,0],
                          sin*width/height, cos, translation[:,1]), dim=1).view(batch,2,3)
    grid = F.affine_grid(matrix, person.shape, align_corners=False)

    def move(value):
        return F.grid_sample(value, grid, padding_mode="border", align_corners=False)

    with torch.no_grad():
        target_moved = ema(move(person), move(pose), garment)["output_rgb"]
    return F.l1_loss(move(prediction), target_moved)


class PhaseBCosineSchedule(CosineAnnealingLR):
    def get_lr(self):
        return self._get_closed_form_lr()

    def _get_closed_form_lr(self):
        progress = (1 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2
        largest_base_lr = max(self.base_lrs)
        return [
            base * (progress + (1 - progress) * self.eta_min / largest_base_lr)
            for base in self.base_lrs
        ]


def update_ema(ema, model):
    with torch.no_grad():
        for avg, live in zip(ema.parameters(), model.parameters(), strict=True):
            avg.lerp_(live, .005)
        for avg, live in zip(ema.buffers(), model.buffers(), strict=True):
            avg.copy_(live)


def save_atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def checkpoint(model, ema, discriminator, optimizer, disc_opt, scheduler, epoch, phase, best, config):
    return {"model": model.state_dict(), "ema": ema.state_dict(), "discriminator": discriminator.state_dict(),
            "optimizer": optimizer.state_dict(), "disc_optimizer": disc_opt.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "epoch": epoch, "phase": phase, "best": best, "model_config": config,
            "seed": SEED, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate()}


def psnr(prediction, target):
    mse = (prediction - target).square().mean(dim=(1,2,3)).clamp_min(1e-10)
    return -10 * mse.log10()


def as_tile(value):
    array = value[0].detach().clamp(0, 1).permute(1,2,0).cpu().numpy()
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    return Image.fromarray(np.rint(array * 255).astype(np.uint8)).resize((120,180), Image.Resampling.LANCZOS)


def strip(path, tiles):
    canvas = Image.new("RGB", (126*len(tiles), 207), "#212621")
    labels = ImageDraw.Draw(canvas)
    for i, (label, tile) in enumerate(tiles):
        labels.text((i*126+4,5),label,fill="white")
        canvas.paste(as_tile(tile), (i*126+3,23))
    canvas.save(path, quality=93)


@torch.inference_mode()
def evaluate(model, loader, perceptual, device, output, phase):
    model.eval()
    totals = {"psnr": [], "ssim": [], "lpips": [], "roi_mae": []}
    for index, (person, pose, garment, target, mask, _) in enumerate(loader):
        person, pose, garment, target, mask = [t.to(device, non_blocking=True) for t in (person,pose,garment,target,mask)]
        if phase == "A":
            flow, visibility, _ = model.predict_flow(torch.cat((person,pose), dim=1), garment)
            warped = warp_with_flow(garment, flow)
            alpha = visibility * warped[:,3:]
            composed = warped[:,:3] * alpha + person * (1 - alpha)
            out = {"output_rgb": composed, "warped_rgb": warped[:,:3], "flow": flow,
                   "shading": torch.ones_like(warped[:,:3]), "alpha_roi": alpha}
        else:
            out = model(person, pose, garment)
        prediction = out["output_rgb"]
        totals["psnr"].extend(psnr(prediction, target).tolist())
        totals["lpips"].extend(perceptual(2*prediction-1, 2*target-1).flatten().tolist())
        totals["roi_mae"].append(float(weighted_mean((prediction-target).abs(), mask)))
        for pred, truth in zip(prediction, target, strict=True):
            a = pred.permute(1,2,0).cpu().numpy()
            b = truth.permute(1,2,0).cpu().numpy()
            totals["ssim"].append(float(structural_similarity(a, b, data_range=1., channel_axis=-1)))
        if index == 0:
            flow_color = torch.cat((out["flow"] * .4 + .5, torch.full_like(mask, .45)), dim=1)
            strip(output, [("Input",person), ("Flow",flow_color), ("Warp",out["warped_rgb"]),
                           ("Shading",out["shading"] / 1.5), ("Alpha ROI",out["alpha_roi"]),
                           ("Prediction",prediction), ("Teacher",target)])
    return {name: float(np.mean(values)) for name,values in totals.items()}


def curves(path, metrics):
    rows = [row for row in read_lines(metrics) if row["event"] == "epoch"]
    if not rows:
        return
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    x = [i + 1 for i in range(len(rows))]
    axes[0].plot(x, [row["mean_loss"] for row in rows])
    axes[0].set_title("Mean total loss")
    axes[1].plot(x, [row["validation"]["psnr"] for row in rows])
    axes[1].set_title("Validation PSNR (dB)")
    axes[2].plot(x, [row["validation"]["lpips"] for row in rows])
    axes[2].set_title("Validation LPIPS")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def export_m5(archive, config, model):
    cpu = deepcopy(model).float().cpu().eval()
    network = fuse_student_for_inference(cpu)
    with torch.inference_mode():
        torch.manual_seed(SEED)
        sample = [torch.rand(1,c,96,64) for c in (3,9,4)]
        error = (network(*sample)["output_rgb"] - cpu(*sample)["output_rgb"]).abs().max().item()
    if error > 1e-5:
        raise RuntimeError(f"Conv-BN fusion error: {error}")
    out = archive / "checkpoints/pf_warptryon_m5_fp16.safetensors"
    temporary = out.with_suffix(".safetensors.tmp")
    save_file({key: value.half().contiguous() for key,value in network.state_dict().items()}, temporary,
              metadata={"format": "pfwarp-fused-v1", "model_config": json.dumps(config),
                        "layout": "contiguous", "fp32_fusion_max_abs_error": str(error)})
    os.replace(temporary, out)


def train(args, on_epoch=None):
    valid_archive(args.archive)
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    config = MODEL_CONFIG
    device = torch.device("cuda")
    checkpoints = args.archive / "checkpoints"
    logs = args.archive / "training_logs"
    grids = logs / "epoch_progression"
    checkpoints.mkdir(parents=True, exist_ok=True)
    grids.mkdir(parents=True, exist_ok=True)
    history = logs / "metrics_history.jsonl"
    train_data, val_data = TeacherPairs(args.archive,"train"), TeacherPairs(args.archive,"val")
    loaders = dict(batch_size=args.batch_size,num_workers=args.workers,pin_memory=True)
    train_batches = DataLoader(train_data, shuffle=True, drop_last=True, **loaders)
    val_batches = DataLoader(val_data, **loaders)
    if not len(train_batches):
        raise ValueError("Batch size exceeds the accepted training pool")

    student = PFWarpTryOnLite(**config).to(device)
    ema = deepcopy(student).eval().requires_grad_(False)
    discriminator = MultiScalePatchDiscriminator().to(device)
    perceptual = lpips.LPIPS(net="vgg").eval().requires_grad_(False).to(device)
    gradient = GradientEdgeLoss()
    disc_opt = torch.optim.AdamW(discriminator.parameters(), lr=1e-4, betas=(.5,.99))
    latest = checkpoints / "latest.pt"
    resume = torch.load(latest, map_location="cpu", weights_only=False) if latest.is_file() else None
    best = -math.inf
    if resume:
        if resume["model_config"] != config:
            raise RuntimeError("Checkpoint model config mismatch")
        student.load_state_dict(resume["model"])
        ema.load_state_dict(resume["ema"])
        discriminator.load_state_dict(resume["discriminator"])
        disc_opt.load_state_dict(resume["disc_optimizer"])
        torch.set_rng_state(resume["torch_rng"])
        torch.cuda.set_rng_state_all(resume["cuda_rng"])
        random.setstate(resume["python_rng"])
        best = resume["best"]

    for phase, count in (("A",15),("B",60)):
        if resume and phase < resume["phase"]:
            continue
        first = resume["epoch"] + 1 if resume and phase == resume["phase"] else 1
        if first > count:
            continue
        student.generator.requires_grad_(phase=="B")
        param_groups = [{"params": student.flow_net.parameters(), "lr": 2e-4 if phase=="A" else 4e-5}]
        if phase == "B":
            param_groups.append({"params": student.generator.parameters(), "lr": 2e-4})
        opt = torch.optim.AdamW(param_groups, betas=(.9,.99))
        scheduler = PhaseBCosineSchedule(opt, T_max=count - 1, eta_min=1e-5) if phase == "B" else None
        if resume and phase == resume["phase"]:
            opt.load_state_dict(resume["optimizer"])
            if scheduler:
                if resume.get("scheduler"):
                    scheduler.load_state_dict(resume["scheduler"])
                else:
                    scheduler.step(first - 1)
        for epoch in range(first,count+1):
            student.train()
            learning_rates = [group["lr"] for group in opt.param_groups]
            step_losses = []
            for step, batch in enumerate(train_batches,1):
                person, pose, garment, target, mask, fabric = [t.to(device,non_blocking=True) for t in batch]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if phase == "A":
                        flow, visibility, pyramid = student.predict_flow(torch.cat((person,pose),dim=1),garment)
                        warped = warp_with_flow(garment, flow)
                        artwork = weighted_mean((warped[:,:3]-target).abs(),fabric)
                        appearance = perceptual((warped[:,:3]*2-1)*fabric,(target*2-1)*fabric).mean()
                        visibility_loss = F.binary_cross_entropy_with_logits(
                            torch.logit(visibility.float().clamp(.001,.999)),fabric.float())
                        alpha_loss = F.l1_loss(warped[:,3:4],fabric)
                        smooth = torch.stack([second_order_flow_smoothness(s) for s in pyramid]).mean()
                        loss = artwork + .5*appearance + .25*alpha_loss + .15*visibility_loss + .4*smooth
                        parts = dict(warp_l1=artwork,lpips=appearance,visibility=visibility_loss,alpha=alpha_loss,flow_tv=smooth)
                    else:
                        out = student(person,pose,garment)
                        result = out["output_rgb"]
                        logo = warp_with_flow(logo_uv(garment),out["flow"]).detach().clamp(0,1) * fabric
                        roi_weight = 1 + 2*logo
                        pixel = F.l1_loss(result,target)
                        edge = gradient(result,target,roi_weight)
                        logo_l1 = ((result-target).abs()*2*logo).mean()
                        appearance = perceptual(result*2-1,target*2-1).mean()
                        identity = weighted_mean((result-person).abs(),1-mask)
                        alpha = F.binary_cross_entropy_with_logits(out["alpha_roi_logits"].float(),mask)
                        smooth = torch.stack([second_order_flow_smoothness(s) for s in out["pyramid_flows"]]).mean()
                        temporal = jitter_loss(ema,person,pose,garment,result)
                        adv = result.new_zeros(())
                        d_loss = result.new_zeros(())
                        if epoch > 15:
                            discriminator.train().requires_grad_(True)
                            disc_opt.zero_grad(set_to_none=True)
                            real = discriminator(target,person)
                            fake = discriminator(result.detach(),person)
                            d_loss = sum(F.relu(1-r).mean() + F.relu(1+f).mean()
                                         for r,f in zip(real,fake,strict=True)) / len(real)
                            d_loss.backward()
                            disc_opt.step()
                            discriminator.eval().requires_grad_(False)
                            adv = -sum(t.mean() for t in discriminator(result,person)) / len(real)
                        loss = (pixel + logo_l1 + .8*edge + .25*appearance + .5*identity +
                                .35*alpha + .35*temporal + .2*smooth + .05*adv)
                        parts = dict(l1=pixel,grad=edge,lpips=appearance,logo=logo_l1,identity=identity,
                                     alpha=alpha,flow_tv=smooth,temporal=temporal,gan=adv,disc=d_loss)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at {phase}/{epoch}/{step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 5)
                opt.step()
                update_ema(ema,student)
                detached = {key: float(value.detach()) for key,value in parts.items()}
                step_losses.append(float(loss))
                append_record(history, {"event":"step","phase":phase,"epoch":epoch,"step":step,
                                        "loss":step_losses[-1], **detached})
                if step == 1 or step % 20 == 0:
                    print(f"Phase {phase} epoch {epoch}/{count} step {step}/{len(train_batches)} "
                          f"loss={step_losses[-1]:.6f}", flush=True)
            val = evaluate(ema,val_batches,perceptual,device,grids/f"phase{phase}_epoch_{epoch:03}.jpg",phase)
            mean_loss = float(np.mean(step_losses))
            append_record(history, {"event":"epoch","phase":phase,"epoch":epoch,
                                    "mean_loss":mean_loss,"learning_rates":learning_rates,"validation":val})
            score = val["psnr"] + 20*val["ssim"] - 35*val["lpips"]
            improved = phase == "B" and score > best
            if improved:
                best = score
            if scheduler and epoch < count:
                scheduler.step()
            state = checkpoint(student,ema,discriminator,opt,disc_opt,scheduler,epoch,phase,best,config)
            save_atomic(latest,state)
            if phase == "A" and epoch == 15:
                save_atomic(checkpoints/"phaseA_flow_warmup_last.pt",state)
            if phase == "B" and epoch % 20 == 0:
                save_atomic(checkpoints/f"phaseB_epoch_{epoch:03}.pt",state)
            if improved:
                save_atomic(checkpoints/"pf_warptryon_best_ema.pt",state)
                write_json(logs/"best_validation.json",{"phase":phase,"epoch":epoch,**val})
            curves(logs/"loss_curves.png",history)
            print(f"Phase {phase} epoch {epoch}/{count} loss={mean_loss:.6f} "
                  f"PSNR={val['psnr']:.4f} SSIM={val['ssim']:.6f} LPIPS={val['lpips']:.6f} "
                  f"lr={learning_rates[-1]:.8f}", flush=True)
            if on_epoch:
                on_epoch(phase, epoch)
    winner = torch.load(checkpoints/"pf_warptryon_best_ema.pt",map_location="cpu",weights_only=False)
    ema.load_state_dict(winner["ema"])
    export_m5(args.archive, config, ema)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--workers",type=int,default=2)
    train(p.parse_args())


if __name__ == "__main__":
    main()
