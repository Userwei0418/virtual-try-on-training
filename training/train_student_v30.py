"""Two-phase BF16 V3.0 distillation with a hard held-out warp gate."""
from copy import deepcopy
import json
from pathlib import Path
import random
from time import perf_counter

import lpips
import numpy as np
from safetensors.torch import save_file
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from training.archive import SEED, read_lines, write_json
from training.calibrate_uv_prior_v30 import PARAMETERS, fit, garment_input, mask_iou, preview
from training.dataset_v30 import FramingBatches, LANDSCAPE, PORTRAIT, TeacherPairsV30, add_bulk, tensors
from training.pf_warp_tryon_model import fuse_student_for_inference, second_order_flow_smoothness
from training.pf_warp_tryon_v30 import PFWarpTryOnV30
from training.pose_and_losses import GradientEdgeLoss, camera_conditions_v30, jacobian_folding_loss
from training.train_student import PhaseBCosineSchedule, curves, psnr, save_atomic, update_ema, weighted_mean


PHASES = (("A", 20), ("B", 70))
LOGO_GATE = .65
BEST = "student_v30_best.safetensors"
FUSED = "student_v30_fused_fp16.safetensors"


class PhaseAGateFailed(RuntimeError):
    """The trained warp failed to align the held-out print."""


def supervised_warp(out, logo_uv):
    grid = out["sample_grid"]
    return F.grid_sample(logo_uv.expand(len(grid), -1, -1, -1), grid, align_corners=False).float()


def mask_bce(predicted, target):
    return F.binary_cross_entropy(predicted.float().clamp(0, 1) * .9998 + .0001, target)


def l1_region(predicted, target, weight):
    return weighted_mean((predicted.float() - target).abs(), weight)


def regularization(out):
    ctrl = out["delta_tps_4x4"].float()
    tv = ctrl.diff(dim=-1).abs().mean() + ctrl.diff(dim=-2).abs().mean()
    delta = out["delta_local"].float()
    return .05 * tv + .04 * delta.abs().mean() + .50 * jacobian_folding_loss(out["sample_grid"]) + .25 * second_order_flow_smoothness(delta)


def phase_a(out, target, masks, ink):
    fabric, hull, fg, _, logo = masks.split(1, 1)
    return {
        "fabric_rgb": 2. * l1_region(out["warped_rgb"], target, fabric * (1 - fg)),
        "ink_rgb": 6. * l1_region(out["warped_rgb"], target, torch.maximum(ink.detach(), logo)),
        "ink_bce": 1.5 * mask_bce(ink, logo),
        "fabric_bce": 1.5 * mask_bce(out["warped_alpha"], hull),
        "flow_regularization": regularization(out),
    }


def phase_b(out, person, target, masks, ink, gradient, perceptual):
    fabric, _, fg, erase, logo = masks.split(1, 1)
    edge = (F.max_pool2d(fabric, 11, 1, 5) + F.max_pool2d(-fabric, 11, 1, 5)).clamp(0, 1)
    prediction = out["output_rgb"].float()
    return {
        "rgb": 1.5 * F.l1_loss(prediction, target) + 2.5 * l1_region(prediction, target, fabric + erase),
        "inpaint": 3. * l1_region(out["erased_person"], target, (1 - fabric) * (erase + edge)),
        "ink": 5. * l1_region(out["shaded_cloth"], target, torch.maximum(ink.detach(), logo)) + mask_bce(ink, logo),
        "gradient": 1.2 * gradient(prediction, target, 1 + 3 * logo + 2 * edge),
        "lpips": .35 * perceptual(prediction * 2 - 1, target * 2 - 1).mean(),
        "masks": (.8 * F.binary_cross_entropy_with_logits(out["erase_logits"].float(), erase)
                  + .8 * F.binary_cross_entropy_with_logits(out["fg_occ_logits"].float(), fg)
                  + 2. * weighted_mean(out["edit_alpha"].float(), out["head_keepout"].float())),
        "background": 1.5 * l1_region(prediction, person, (1 - fabric - erase - edge).clamp(0, 1)),
        "shade": .15 * ((out["shading"].float() - 1).square() * fabric).mean(),
    }


def temporal_loss(ema, batch, out, garment, anchors):
    valid = batch["temporal"]
    if not valid.any().item():
        return out["output_rgb"].new_zeros(())
    with torch.no_grad():
        next_frame = ema(batch["neighbor"][valid], batch["neighbor_points"][valid],
                         garment.expand(int(valid.sum()), -1, -1, -1), anchors)["output_rgb"]
    truth_motion = batch["target"][valid] - batch["neighbor_target"][valid]
    student_motion = out["output_rgb"][valid] - next_frame
    return .25 * F.l1_loss(student_motion, truth_motion)


@torch.inference_mode()
def evaluate(ema, archive, cloth, anchors, logo, perceptual, device, phase, image_path=None):
    results, checks = {}, []
    for label, shape in (("portrait", PORTRAIT), ("landscape_closeup", LANDSCAPE)):
        val = TeacherPairsV30(archive, "val", shape, style=0)
        batches = DataLoader(val, batch_size=3, num_workers=0)
        scores, ink_scores, psnr_scores, ssim_scores, lpips_scores = [], [], [], [], []
        crop_count = 0
        for batch_idx, batch in enumerate(batches):
            batch = tensors(batch, device)
            person, points, target = (batch[key] for key in ("person", "points", "target"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = ema(person, points, cloth.expand(len(person), -1, -1, -1), anchors, flow_only=phase == "A")
            ink = supervised_warp(out, logo)
            truth_ink = batch["mask"][:, 4:]
            visible_logo = (truth_ink > .5).sum(dim=(1, 2, 3)) >= 12
            values = mask_iou(ink, truth_ink)
            ink_scores.extend(values[visible_logo].tolist())
            scores.extend(mask_iou(out["warped_alpha"], batch["mask"][:, 1:2]).tolist())
            crop_count += int(((points[:, 0, 1] >= -.12) & (points[:, 0, 1] <= .08)
                               & (points[:, 23:25, 1].mean(1) > 1.05)).sum())
            if phase == "B":
                prediction = out["output_rgb"].float()
                psnr_scores.extend(psnr(prediction, target).tolist())
                lpips_scores.extend(perceptual(prediction * 2 - 1, target * 2 - 1).flatten().tolist())
                outputs = prediction.permute(0, 2, 3, 1).cpu().numpy()
                targets = target.permute(0, 2, 3, 1).cpu().numpy()
                ssim_scores.extend(structural_similarity(x, y, channel_axis=2, data_range=1.)
                                   for x, y in zip(outputs, targets, strict=True))
            if image_path and batch_idx in (0, max(1, len(batches) // 2)):
                warp = torch.lerp(person, out["warped_rgb"].float(), out["warped_alpha"].float())
                edit = out.get("output_rgb", warp)
                checks.append(([v[0] for v in (person, target, warp, edit,
                                torch.cat((truth_ink, ink, torch.zeros_like(ink)), 1))],
                               f"{label} · validation {batch_idx + 1}"))
        if not ink_scores:
            raise ValueError(f"{label}: no held-out visible ink to evaluate")
        results[label] = {"samples": len(val), "visible_ink_samples": len(ink_scores),
                          "extreme_crop_samples": crop_count, "logo_iou": float(np.mean(ink_scores)),
                          "fabric_iou": float(np.mean(scores))}
        if phase == "B":
            results[label].update(psnr=float(np.mean(psnr_scores)), ssim=float(np.mean(ssim_scores)),
                                  lpips=float(np.mean(lpips_scores)))
    if image_path:
        preview(checks, image_path, ("Input", "Teacher", "Warp", "Student", "Teacher / student ink"))
    return results


def save_deployment(archive, ema):
    ready = archive / "checkpoints"
    for name, state in ((BEST, ema.state_dict()), (FUSED, fuse_student_for_inference(ema).state_dict())):
        destination = ready / name
        tmp = destination.with_suffix(".tmp")
        dtype = torch.float16 if name == FUSED else torch.float32
        tensors = {key: (value.to(dtype=dtype) if value.is_floating_point() and key != "uv_coefficients" else value)
                   .cpu().contiguous() for key, value in state.items()}
        save_file(tensors, str(tmp), metadata={"architecture": "PFWarpTryOnV30", "uv": "outer-trapezoid-v30"})
        tmp.replace(destination)


def train(archive, batch_size, workers, on_epoch=None):
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("V3.0 requires native CUDA BF16")
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    checkpoints = archive / "checkpoints"
    logs = archive / "training_logs"
    visual = archive / "evaluations/convergence"
    for folder in (checkpoints, logs, visual):
        folder.mkdir(parents=True, exist_ok=True)
    calibrate = archive / "evaluations/preflight/uv_prior_calibration.json"
    if calibrate.is_file():
        choices = json.loads(calibrate.read_text())["fitted"]
        coefficients = [choices[key] for key in PARAMETERS]
    else:
        coefficients = fit(archive, device)
    resume_path = checkpoints / "student_v30_resume.pt"
    resume = torch.load(resume_path, map_location=device, weights_only=True) if resume_path.is_file() else None
    metrics = logs / "metrics_history.jsonl"
    rows = read_lines(metrics)
    if rows and resume is None:
        # An interruption within the first epoch leaves no compatible optimizer state.
        metrics.rename(metrics.with_name("interrupted_before_first_checkpoint.jsonl"))
        rows = []
    if rows and resume:
        latest = max((row["epoch"] for row in rows if row["event"] == "epoch"), default=0)
        if latest > resume["global_epoch"] or rows[-1]["event"] == "step":
            kept = [row for row in rows if row["epoch"] <= resume["global_epoch"]]
            metrics.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in kept))
    data = {shape: TeacherPairsV30(archive, "train", shape) for shape in (PORTRAIT, LANDSCAPE)}
    cloth, anchors, logo = garment_input(device)
    student = PFWarpTryOnV30().to(device=device, memory_format=torch.channels_last)
    student.uv_coefficients.copy_(torch.tensor(coefficients, device=device))
    ema = deepcopy(student).requires_grad_(False).eval()
    gradient = GradientEdgeLoss().to(device)
    perceptual = lpips.LPIPS(net="alex").to(device).requires_grad_(False).eval()
    best = -float("inf")
    if resume:
        student.load_state_dict(resume["model"])
        ema.load_state_dict(resume["ema"])
        best = resume["best"]
    for phase, epochs in PHASES:
        if resume and resume["phase"] == "B" and phase == "A":
            continue
        if phase == "A":
            student.generator.requires_grad_(False)
            optimizer = torch.optim.AdamW(student.flow_net.parameters(), lr=3e-4, weight_decay=1e-4, fused=True)
            scheduler = None
        else:
            student.generator.requires_grad_(True)
            optimizer = torch.optim.AdamW([{"params": student.generator.parameters(), "lr": 2.5e-4},
                                          {"params": student.flow_net.parameters(), "lr": 8e-5}],
                                          weight_decay=1e-4, fused=True)
            scheduler = PhaseBCosineSchedule(optimizer, T_max=epochs, eta_min=1e-5)
        start = 1
        if resume and resume["phase"] == phase:
            optimizer.load_state_dict(resume["optimizer"])
            if scheduler:
                scheduler.load_state_dict(resume["scheduler"])
            start = resume["epoch"] + 1
        for epoch in range(start, epochs + 1):
            global_epoch = epoch if phase == "A" else epoch + PHASES[0][1]
            student.train()
            if phase == "A":
                student.generator.eval()
            started = perf_counter()
            loaders = [DataLoader(data[shape], batch_sampler=FramingBatches(
                data[shape], batch_size, SEED, global_epoch, phase), num_workers=workers,
                pin_memory=True) for shape in (PORTRAIT, LANDSCAPE)]
            losses = []
            with metrics.open("a", encoding="utf-8", buffering=1) as handle:
                for pair in zip(*loaders, strict=True):
                    for raw in pair:
                        batch = tensors(raw, device)
                        person, points, target, masks = (batch[key] for key in ("person", "points", "target", "mask"))
                        conditions = camera_conditions_v30(points, anchors, *person.shape[-2:], student.uv_coefficients)
                        if phase == "B":
                            person, erase = add_bulk(person, points, masks, conditions[0])
                            masks[:, 3:4] = erase
                        garment = cloth.expand(len(person), -1, -1, -1)
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = student(person.contiguous(memory_format=torch.channels_last), points, garment,
                                          anchors, flow_only=phase == "A", conditions=conditions)
                        ink = supervised_warp(out, logo)
                        if phase == "A":
                            terms = phase_a(out, target, masks, ink)
                        else:
                            terms = phase_b(out, person, target, masks, ink, gradient, perceptual)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                terms["temporal"] = temporal_loss(ema, batch, out, cloth, anchors)
                        loss = sum(terms.values())
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(student.parameters(), 5., error_if_nonfinite=True)
                        optimizer.step()
                        update_ema(ema, student)
                        numbers = torch.stack([loss.detach(), *(term.detach() for term in terms.values())]).tolist()
                        losses.append(numbers[0])
                        handle.write(json.dumps({"event": "step", "phase": phase, "epoch": global_epoch,
                                                 "step": len(losses), "shape": list(person.shape[-2:]),
                                                 "loss": numbers[0], "terms": dict(zip(terms, numbers[1:]))},
                                                allow_nan=False) + "\n")
                if scheduler:
                    scheduler.step()
                save_visual = epoch % 5 == 0 or epoch == epochs
                validation = evaluate(ema, archive, cloth, anchors, logo, perceptual, device, phase,
                                      visual / f"phase{phase}_{epoch:03d}.jpg" if save_visual else None)
                flat = dict(logo_iou=min(values["logo_iou"] for values in validation.values()))
                if phase == "B":
                    flat.update({key: float(np.mean([x[key] for x in validation.values()]))
                                 for key in ("psnr", "ssim", "lpips")})
                    score = min(values["psnr"] for values in validation.values())
                    if score > best:
                        best = score
                        save_deployment(archive, ema)
                        write_json(logs / "deployment_selection.json",
                                   {"epoch": global_epoch, "selection": "worst-aspect PSNR", "metrics": validation})
                entry = {"event": "epoch", "phase": phase, "epoch": global_epoch, "phase_epoch": epoch,
                         "mean_loss": float(np.mean(losses)), "validation": flat, "aspects": validation,
                         "seconds": perf_counter() - started,
                         "lr": [group["lr"] for group in optimizer.param_groups]}
                handle.write(json.dumps(entry, allow_nan=False) + "\n")
            checkpoint = dict(model=student.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                              scheduler=scheduler.state_dict() if scheduler else None, epoch=epoch,
                              phase=phase, global_epoch=global_epoch, best=best)
            save_atomic(resume_path, checkpoint)
            if (phase == "A" and epoch == epochs) or (phase == "B" and (epoch % 20 == 0 or epoch == epochs)):
                save_atomic(checkpoints / f"student_v30_phase{phase}_{epoch:03d}.pt", checkpoint)
            if phase == "B" and save_visual:
                curves(logs / "loss_curves.png", metrics)
            fields = " ".join(f"{k.upper()}={v:.4f}" for k, v in flat.items())
            print(f"Stage 2 {phase} epoch {epoch}/{epochs} loss={entry['mean_loss']:.4f} {fields}", flush=True)
            if on_epoch:
                on_epoch(phase, epoch)
        if phase == "A":
            last = next(row for row in reversed(read_lines(metrics)) if row["event"] == "epoch" and row["phase"] == "A")
            verdict = {"passed": last["validation"]["logo_iou"] >= LOGO_GATE, "minimum": LOGO_GATE,
                       "aspects": last["aspects"], "phase_b_started": False}
            write_json(logs / "phase_a_gate.json", verdict)
            if not verdict["passed"]:
                raise PhaseAGateFailed(f"Phase A held-out logo IoU {last['validation']['logo_iou']:.4f} < {LOGO_GATE:.2f}")
    return best
