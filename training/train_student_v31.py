"""Fine-tune verified pretrained backbones on licensed, clip-grouped V3.1 pairs."""
from copy import deepcopy
import json
from pathlib import Path
import random
from time import perf_counter

import cv2
import lpips
import numpy as np
from safetensors.torch import save_file
from PIL import Image
from skimage.metrics import structural_similarity
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from training.archive import SEED, read_lines, sha256, write_json
from training.calibrate_uv_prior_v30 import PARAMETERS, garment_input, mask_iou, preview
from training.dataset_v30 import (FramingBatches, LANDSCAPE, PORTRAIT, TeacherPairsV30,
                                  add_bulk, camera_frame, chin_only_window, tensors)
from training.hardware import cuda_amp_dtype
from training.pf_warp_tryon_model import fuse_student_for_inference
from training.pf_warp_tryon_v31 import (BACKBONES, FLOW_WEIGHTS, PFWarpTryOnV31, RESNET34_CARD,
                                      RESNET34_REVISION, RESNET34_URL, SEMANTIC_WEIGHTS_SHA256,
                                      resnet34_pretrained_path)
from training.pose_and_losses import GradientEdgeLoss, camera_conditions_v30
from training.real_sources_v31 import MODEL, SemanticParser
from training.teacher_v30 import photograph
from training.teacher_clothing_qc import excluded_pairs
from training.train_student import PhaseBCosineSchedule, psnr, save_atomic
from training.train_student_v30 import phase_a, phase_b, supervised_warp


MIN_REAL_TRAIN = 950
BULKY_AUGMENTATION_PROBABILITY = .45
LOGO_UV_ALIGNMENT_WEIGHT = .8
MASK_POSITIVE_WEIGHT = .28
VISIBLE_FABRIC_WEIGHT = .35
CONFIG = {"backbone": "resnet34", "raft_scale": 1.0, "pretrained_correspondence": False}
BEST = "student_v31_best.safetensors"
FUSED = "student_v31_fused_fp16.safetensors"


class V31Pairs(TeacherPairsV30):
    def __init__(self, archive, split, shape, style=None):
        self.archive, self.shape, self.style = archive, shape, style
        self.training = split == "train"
        real = read_lines(archive / "datasets/dataset_manifest_v31_real.jsonl")
        seen_split, source_hash = {}, {}
        for row in real:
            if seen_split.setdefault(row["job_id"], row["split"]) != row["split"]:
                raise ValueError(f"Photographer group crosses splits: {row['job_id']}")
            if source_hash.setdefault(row["original_sha256"], row["split"]) != row["split"]:
                raise ValueError(f"Source pixels cross splits: {row['sample_id']}")
        excluded = excluded_pairs(archive)
        usable = [r for r in real if r["split"] == split and r["accepted"] and r["source_kind"] == "licensed_photo"
                  and r["sample_id"] not in excluded]
        minimum = MIN_REAL_TRAIN if self.training else 1
        if len(usable) < minimum:
            raise ValueError(f"V3.1 requires {minimum} real-person {split} pairs, found {len(usable)}")
        self.rows = usable
        self.neighbors = {}
        flow = read_lines(archive / "datasets/v31_flow_supplement.jsonl") if self.training else []
        if flow:
            self.rows = self.rows + [row for row in flow if row["accepted"] and row["split"] == "train"]
        self.closeup_eligible = None
        if self.training and shape == LANDSCAPE:
            self.closeup_eligible = set()
            rng = random.Random(SEED)
            for index, row in enumerate(self.rows):
                folder = archive / row["pair"]
                points = np.load(folder / "pose33.npy", allow_pickle=False)
                with Image.open(folder / row["person_name"]) as image:
                    source_shape = (image.height, image.width)
                if chin_only_window(points, source_shape, rng) is not None:
                    self.closeup_eligible.add(index)
        self.parser = None

    def frame_transform(self, source, points, style, seed):
        return camera_frame(source, points, self.shape, style, random.Random(seed), chin_only=self.training)

    def __getitem__(self, index):
        sample_id = index[0] if isinstance(index, tuple) else index
        result = super().__getitem__(index)
        row = self.rows[sample_id]
        folder = self.archive / row["pair"]
        with np.load(folder / "parse6.npz", allow_pickle=False) as stored:
            raw = stored["probability"]
            if raw.ndim == 4 and raw.shape[-1] == 1:
                raw = raw[..., 0]
        with Image.open(folder / row["person_name"]) as original:
            source_w, source_h = original.size
        if isinstance(index, tuple):
            _, style, seed, _ = index
        else:
            import hashlib
            stable = hashlib.blake2s(row["sample_id"].encode(), digest_size=4).digest()
            style = 0 if self.style is None else self.style
            seed = int.from_bytes(stable, "big") ^ SEED
        landmarks = np.load(folder / "pose33.npy", allow_pickle=False)
        source_canvas = np.broadcast_to(np.zeros((1, 1, 3), dtype=np.uint8), (source_h, source_w, 3))
        inv, _ = self.frame_transform(source_canvas, landmarks, style, seed)
        h, w = self.shape
        ph, pw = ((96, 172) if w > h else (144, 96))
        source_scale = np.array((raw.shape[2] / source_w, raw.shape[1] / source_h))
        dest_scale = np.array((w / pw, h / ph))
        inv[:, 2] = (inv[:, :2] @ ((dest_scale - 1) / 2) + inv[:, 2] + .5) * source_scale - .5
        inv[:, :2] *= source_scale[:, None] * dest_scale
        semantic = cv2.warpAffine(raw.transpose(1, 2, 0), inv, (pw, ph),
                                  flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        result["semantic"] = semantic.transpose(2, 0, 1).copy()
        return result


def precompute_flow_supplement(archive):
    source = read_lines(archive / "datasets/dataset_manifest.jsonl")
    selected = [row for row in source if row["source_kind"] == "flow_photoreal"
                and row["accepted"] and row["split"] == "train"
                and row["pair"].startswith("datasets/rescued_flow_pairs/")]
    supplements = archive / "datasets/flow_semantic_v31"
    supplements.mkdir(parents=True, exist_ok=True)
    parser = SemanticParser()
    for row in selected:
        original = archive / row["pair"]
        folder = supplements / row["sample_id"]
        folder.mkdir(exist_ok=True)
        for item in original.iterdir():
            target = folder / item.name
            if not target.exists():
                target.hardlink_to(item)
        bundle = folder / "parse6.npz"
        if not bundle.is_file():
            maps = parser(photograph(folder / row["person_name"]))
            np.savez_compressed(bundle, probability=np.uint8(np.rint(maps * 255)))
        row["pair"] = str(folder.relative_to(archive))
        row["supplemental_synthetic"] = True
    destination = archive / "datasets/v31_flow_supplement.jsonl"
    destination.write_text("".join(json.dumps(r) + "\n" for r in selected))
    return len(selected)


def provenance(archive, config):
    import torchvision

    def info(weights):
        final = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[1]
        if not final.is_file():
            raise ValueError(f"Pretrained artifact missing: {final.name}")
        return {"enum": weights.name, "url": weights.url, "sha256": sha256(final),
                "implementation_license": "BSD-3-Clause",
                "checkpoint_terms_verified": False,
                "publisher_license_note": "https://docs.pytorch.org/vision/stable/models.html#general-information-on-pre-trained-weights"}

    parser_sha = sha256(MODEL)
    if parser_sha != SEMANTIC_WEIGHTS_SHA256:
        raise ValueError("Semantic parser weights differ from the verified local checkpoint")
    synthesis = (info(BACKBONES[config["backbone"]][1]) if config["backbone"] != "resnet34" else
                 {"checkpoint": "timm/resnet34.ra4_e3600_r224_in1k", "url": RESNET34_URL,
                  "revision": RESNET34_REVISION, "sha256": sha256(resnet34_pretrained_path()),
                  "implementation_license": "BSD-3-Clause", "checkpoint_license": "Apache-2.0",
                  "checkpoint_terms_verified": True, "license_evidence": RESNET34_CARD})
    pretrained_flow = config.get("pretrained_correspondence", True)
    correspondence = info(FLOW_WEIGHTS) if pretrained_flow else {
        "architecture": "torchvision RAFT-Small", "initialization": "identity_residual",
        "checkpoint_loaded": False, "weight_source": "project_training_only",
        "implementation_license": "BSD-3-Clause",
        "excluded_checkpoint": FLOW_WEIGHTS.name,
        "excluded_checkpoint_dataset_terms": "https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html",
    }
    facts = {"architecture": "PFWarpTryOnV31", "torchvision": torchvision.__version__,
             "synthesis": synthesis, "correspondence": correspondence,
             "training_framing": {"landscape_extreme": "nose_above_frame_with_two_visible_shoulders",
                                  "extreme_horizontal_shoulder_span": [.42, .86],
                                  "bulky_augmentation_probability": BULKY_AUGMENTATION_PROBABILITY},
             "semantic_parser": {"sha256": parser_sha,
                                 "asset": "selfie_multiclass_256x256",
                                 "source": "https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter"},
             "pretrained_backbones": pretrained_flow, "pretrained_synthesis": True, "config": config,
             "logo_uv_alignment_weight": LOGO_UV_ALIGNMENT_WEIGHT,
             "mask_positive_weight": MASK_POSITIVE_WEIGHT, "visible_fabric_weight": VISIBLE_FABRIC_WEIGHT}
    write_json(archive / "training_logs/model_provenance.json", facts)
    return facts


def export(archive, ema, config):
    for name, net, precision in ((BEST, ema, torch.float32),
                                 (FUSED, fuse_student_for_inference(ema), torch.float16)):
        output = archive / "checkpoints" / name
        tmp = output.with_suffix(".tmp")
        values = {key: (val.to(dtype=precision) if val.is_floating_point() and key != "uv_coefficients" else val)
                  .cpu().contiguous() for key, val in net.state_dict().items()}
        save_file(values, str(tmp), metadata={"architecture": "PFWarpTryOnV31", "config": json.dumps(config)})
        tmp.replace(output)


class StudentBatch(nn.Module):
    """Keep garment tensors with each GPU replica and scatter only per-image values."""

    def __init__(self, student, cloth, anchors, amp_dtype):
        super().__init__()
        self.student = student
        self.register_buffer("cloth", cloth, persistent=False)
        self.register_buffer("anchors", anchors, persistent=False)
        self.amp_dtype = amp_dtype

    def forward(self, person, points, semantic, conditions, *, full_precision=False):
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=not full_precision):
            return self.student(person.contiguous(memory_format=torch.channels_last), points,
                                self.cloth.expand(len(person), -1, -1, -1), self.anchors,
                                semantic, conditions=conditions)


def finite_prediction(output):
    return torch.stack([torch.isfinite(output[name]).all() for name in
                        ("output_rgb", "sample_grid", "fg_occ_logits", "erase_logits")]).all().item()


def logo_uv_bounds(logo):
    height, width = logo.shape[-2:]
    pixels = (logo[0, 0] > .5).nonzero().flip(1).float()
    if not len(pixels):
        raise ValueError("The canonical garment needs a nonempty logo mask")
    uv = (pixels + .5) * pixels.new_tensor((2 / width, 2 / height)) - 1
    return uv.amin(0), uv.amax(0)


def logo_uv_alignment(grid, target, bounds):
    lower, upper = bounds
    grid = grid.float()
    # Logo BCE has no grid gradient when the sample misses the ink entirely.
    # Direct UV distance still attracts the grid before silhouette overlap.
    outside = torch.maximum(lower - grid, grid - upper).clamp_min(0).sum(-1)
    support = target[:, 0].float()
    return (outside * support).sum() / support.sum().clamp_min(1.)


def focused_mask_loss(out, masks):
    fabric, _, forearm, erase, _ = masks.split(1, 1)

    def positive_cross_entropy(logits, target):
        target = target.float()
        return (F.softplus(-logits.float()) * target).sum() / target.sum().clamp_min(1.)

    # Leave the full-frame negative term in Phase B. Sleeve and forearm positives
    # otherwise have very little weight relative to the untouched room.
    positive = positive_cross_entropy(out["erase_logits"], erase)
    positive = positive + positive_cross_entropy(out["fg_occ_logits"], forearm)
    support = torch.maximum(fabric, torch.maximum(erase, forearm)).float()
    fabric_error = (out["cloth_mask"].float() - fabric).abs()
    coverage = (fabric_error * support).sum() / support.sum().clamp_min(1.)
    return MASK_POSITIVE_WEIGHT * positive + VISIBLE_FABRIC_WEIGHT * coverage


@torch.inference_mode()
def validation(model, datasets, cloth, anchors, logo, perceptual, archive, epoch, amp_dtype):
    report = {}
    images = []
    for key, data in datasets.items():
        scores = {"psnr": [], "ssim": [], "lpips": [], "logo_iou": [], "face_alpha_max": []}
        for index, raw in enumerate(DataLoader(data, batch_size=2, num_workers=0)):
            batch = tensors(raw, "cuda")
            source, target = batch["person"], batch["target"]
            with torch.autocast("cuda", dtype=amp_dtype):
                output = model(source, batch["points"], cloth.expand(len(source), -1, -1, -1), anchors,
                               batch["semantic"].float() / 255)
            if not finite_prediction(output):
                if amp_dtype == torch.float16:
                    del output
                    output = model(source, batch["points"], cloth.expand(len(source), -1, -1, -1), anchors,
                                   batch["semantic"].float() / 255)
                if not finite_prediction(output):
                    raise FloatingPointError(f"Nonfinite V3.1 {key} validation output at epoch {epoch}")
            rgb = output["output_rgb"].float()
            scores["psnr"].extend(psnr(rgb, target).tolist())
            scores["lpips"].extend(perceptual(rgb * 2 - 1, target * 2 - 1).flatten().tolist())
            for x, y in zip(rgb.permute(0, 2, 3, 1).cpu().numpy(), target.permute(0, 2, 3, 1).cpu().numpy(), strict=True):
                scores["ssim"].append(structural_similarity(x, y, data_range=1., channel_axis=2))
            ink = supervised_warp(output, logo)
            scores["logo_iou"].extend(mask_iou(ink, batch["mask"][:, 4:5]).tolist())
            protected = output["head_keepout"] == 1
            scores["face_alpha_max"].append(float((output["edit_alpha"] * protected).max()))
            if index == 0:
                images.append(([t[0] for t in (source, target, rgb, output["warped_rgb"],
                                              output["edit_alpha"].expand(-1, 3, -1, -1))], key))
        report[key] = {metric: float(np.mean(series)) for metric, series in scores.items()}
        report[key]["face_alpha_max"] = max(scores["face_alpha_max"])
    if epoch == 1 or epoch % 5 == 0:
        path = archive / "evaluations/convergence_v31" / f"epoch_{epoch:03d}.jpg"
        preview(images, path, ("Input", "Teacher", "V3.1", "Warp", "Edit alpha"))
    return report


def train(archive, publisher, epochs=60, batch_size=3, workers=4, until_epoch=None):
    real_data = read_lines(archive / "datasets/dataset_manifest_v31_real.jsonl")
    excluded = excluded_pairs(archive)
    total = len({row["original_sha256"] for row in real_data if row["accepted"] and row["split"] == "train"
                 and row["source_kind"] == "licensed_photo" and row["sample_id"] not in excluded})
    if total < MIN_REAL_TRAIN:
        raise ValueError(f"Stage 2 was gated: {total}/{MIN_REAL_TRAIN} QC-passed real-person training pairs")
    amp_dtype = cuda_amp_dtype()
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    if precompute_flow_supplement(archive):
        from training.archive_v30 import pack
        bundle = archive / "datasets/v31_flow_semantic.tar.zst"
        if not bundle.exists():
            pack(archive, "v31_flow_semantic", ("flow_semantic_v31",))
    data = [V31Pairs(archive, "train", shape) for shape in (PORTRAIT, LANDSCAPE)]
    valid = {tag: V31Pairs(archive, "val", shape, 0) for tag, shape in (("portrait", PORTRAIT), ("closeup", LANDSCAPE))}
    backbone_config = dict(CONFIG)
    net = PFWarpTryOnV31(**backbone_config, pretrained=True)
    provenance(archive, backbone_config)
    net = net.to("cuda", memory_format=torch.channels_last)
    # The calibration sweep is shared with the original outer-garment prior.
    from training.calibrate_uv_prior_v30 import fit
    cal = archive / "evaluations/preflight/uv_prior_calibration_v31.json"
    if not cal.is_file():
        coef = fit(archive, "cuda", samples=150, dataset_type=V31Pairs, output_suffix="_v31")
    else:
        values = json.loads(cal.read_text())["fitted"]
        coef = [values[k] for k in PARAMETERS]
    net.uv_coefficients.copy_(torch.tensor(coef, device="cuda"))
    ema = deepcopy(net).eval().requires_grad_(False)
    optimizer_groups = [
        {"params": net.synthesis.encoder.parameters(), "lr": 6e-5},
        {"params": net.flow.raft.parameters(), "lr": 8e-5},
        {"params": [p for n, p in net.named_parameters()
                    if not n.startswith(("synthesis.encoder.", "flow.raft."))], "lr": 2.5e-4},
    ]
    optimizer = torch.optim.AdamW(optimizer_groups, fused=True, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    normalization = [value for name, value in net.named_buffers()
                     if name.rsplit(".", 1)[-1] in {"running_mean", "running_var", "num_batches_tracked"}]
    scheduler = PhaseBCosineSchedule(optimizer, T_max=epochs, eta_min=1e-5)
    cloth, anchors, logo = garment_input("cuda")
    ink_bounds = logo_uv_bounds(logo)
    forward = StudentBatch(net, cloth, anchors, amp_dtype)
    if torch.cuda.device_count() > 1:
        forward = nn.DataParallel(forward)
    gradient = GradientEdgeLoss().to("cuda")
    perceptual = lpips.LPIPS(net="alex").to("cuda").eval().requires_grad_(False)
    checkpoints = archive / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    history = archive / "training_logs/v31_metrics_history.jsonl"
    state_file = checkpoints / "v31_resume.pt"
    best, start = -float("inf"), 1
    resumed_losses = []
    if state_file.exists():
        state = torch.load(state_file, map_location="cuda", weights_only=True)
        if state["config"] != backbone_config:
            raise ValueError("Checkpoint initialization differs from the selected V3.1 run configuration")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["schedule"])
        if scaler.is_enabled() and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        best, start = state["best"], state["epoch"] + 1
        resumed_losses = state.get("partial_step_losses", [])
        if state.get("cpu_rng") is not None:
            torch.set_rng_state(state["cpu_rng"].cpu())
        if len(state.get("cuda_rng", ())) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])

    def checkpoint(epoch, partial_losses=()):
        return dict(epoch=epoch, best=best, model=net.state_dict(), ema=ema.state_dict(),
                    optimizer=optimizer.state_dict(), schedule=scheduler.state_dict(), config=backbone_config,
                    scaler=scaler.state_dict(), partial_step_losses=list(partial_losses),
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())

    last_epoch = epochs if until_epoch is None else min(epochs, until_epoch)
    for epoch in range(start, last_epoch + 1):
        t0 = perf_counter()
        net.train()
        loaders = [
            DataLoader(dataset, batch_sampler=FramingBatches(
                dataset, batch_size, SEED, epoch, "A", extreme_eligible=dataset.closeup_eligible),
                num_workers=workers, pin_memory=True, generator=torch.Generator().manual_seed(SEED + 2 * epoch + index))
            for index, dataset in enumerate(data)
        ]
        losses = resumed_losses.copy() if epoch == start else []
        completed = len(losses)
        with history.open("a", encoding="utf-8", buffering=1) as stream:
            for batch_index, pair in enumerate(zip(*loaders, strict=True)):
                for aspect_index, raw in enumerate(pair):
                    if 2 * batch_index + aspect_index < completed:
                        continue
                    batch = tensors(raw, "cuda")
                    person, target, points, masks = (batch[key] for key in ("person", "target", "points", "mask"))
                    semantic = batch["semantic"].float() / 255
                    terms = camera_conditions_v30(points, anchors, *person.shape[-2:], net.uv_coefficients)
                    person, erase = add_bulk(person, points, masks, terms[0],
                                             probability=BULKY_AUGMENTATION_PROBABILITY)
                    synthetic_clothes = resize_semantic_erase(erase, masks[:, 3:4], semantic)
                    masks[:, 3:4] = erase
                    optimizer.zero_grad(set_to_none=True)
                    warp_weight = .65 if epoch <= 10 else .25
                    retries = (False, True) if scaler.is_enabled() else (False,)
                    previous = [value.clone() for value in normalization] if scaler.is_enabled() else []
                    for full_precision in retries:
                        out = forward(person, points, synthetic_clothes, terms, full_precision=full_precision)
                        invalid = ["model prediction"]
                        if finite_prediction(out):
                            ink = supervised_warp(out, logo)
                            parts = phase_b(out, person, target, masks, ink, gradient, perceptual)
                            parts["logo_uv_alignment"] = LOGO_UV_ALIGNMENT_WEIGHT * logo_uv_alignment(
                                out["sample_grid"], masks[:, 4:5], ink_bounds)
                            parts["focused_masks"] = focused_mask_loss(out, masks)
                            warp_parts = phase_a(out, target, masks, ink)
                            loss = sum(parts.values()) + warp_weight * sum(warp_parts.values())
                            if torch.isfinite(loss).item():
                                break
                            invalid = [name for name, value in {**parts, **warp_parts}.items()
                                       if not torch.isfinite(value).item()]
                            del ink, parts, warp_parts, loss
                        if full_precision or not scaler.is_enabled():
                            raise FloatingPointError(f"Nonfinite V3.1 loss at epoch {epoch}, "
                                                     f"step {len(losses) + 1}: {', '.join(invalid)}")
                        with torch.no_grad():
                            for running, saved in zip(normalization, previous, strict=True):
                                running.copy_(saved)
                        del out
                        print(f"V3.1 epoch {epoch}/{epochs} step {len(losses) + 1} "
                              "retrying nonfinite FP16 forward in FP32", flush=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=not scaler.is_enabled())
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    updated = scaler.get_scale() >= scale
                    if updated:
                        with torch.no_grad():
                            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), .001)
                            for dst, src in zip(ema.buffers(), net.buffers(), strict=True):
                                dst.copy_(src)
                    value = float(loss.detach())
                    losses.append(value)
                    stream.write(json.dumps({"event": "step", "epoch": epoch, "step": len(losses),
                                             "shape": list(person.shape[-2:]), "loss": value,
                                             "optimizer_updated": updated, "used_fp32_retry": full_precision},
                                            allow_nan=False) + "\n")
                    if len(losses) in (1, 10) or len(losses) % 50 == 0:
                        print(f"V3.1 epoch {epoch}/{epochs} step {len(losses)} · loss={value:.5f}", flush=True)
                    if epoch == 1 and len(losses) in (100, 600):
                        save_atomic(state_file, checkpoint(epoch - 1, losses))
                        publisher.publish(f"Archive V3.1 first epoch partial checkpoint at step {len(losses)}")
            metrics = validation(ema, valid, cloth, anchors, logo, perceptual, archive, epoch, amp_dtype)
            scheduler.step()
            score = min(m["psnr"] for m in metrics.values())
            if score > best:
                best = score
                export(archive, ema, backbone_config)
                write_json(archive / "training_logs/v31_best_validation.json", {"epoch": epoch, "metrics": metrics})
            record = {"event": "epoch", "epoch": epoch, "validation": metrics, "mean_loss": float(np.mean(losses)),
                      "seconds": perf_counter() - t0, "training_real_pairs": total}
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        state = checkpoint(epoch)
        save_atomic(state_file, state)
        if epoch % 10 == 0 or epoch == epochs:
            save_atomic(checkpoints / f"v31_epoch_{epoch:03d}.pt", state)
        publisher.publish(f"Archive V3.1 pretrained fine-tuning epoch {epoch}/{epochs}")
        print(f"V3.1 epoch {epoch}/{epochs} " + " ".join(
            f"{tag} PSNR={m['psnr']:.3f} SSIM={m['ssim']:.4f} LPIPS={m['lpips']:.4f}"
            for tag, m in metrics.items()), flush=True)
    return best


def resize_semantic_erase(updated, old, semantic):
    new_pixels = (updated - old).clamp(0, 1)
    down = F.interpolate(new_pixels, size=semantic.shape[-2:], mode="area")
    clothes = semantic[:, 4:5]
    other = semantic[:, [0, 1, 2, 3, 5]] * (1 - down)
    return torch.cat((other[:, :4], clothes + (1 - clothes) * down, other[:, 4:]), dim=1)
