"""Check whether true source skin can constrain Student forearm false positives."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from probe_student_residual import tile
from training.archive import sha256, write_json
from training.calibrate_uv_prior_v30 import garment_input
from training.dataset_v30 import LANDSCAPE, PORTRAIT, tensors
from training.pf_warp_tryon_v31 import PFWarpTryOnV31, dilate_mask
from training.train_student import psnr
from training.train_student_v31 import V31Pairs


def render(person, out, parse, scale):
    head = out["head_keepout"]
    alpha = out["warped_alpha"]
    original = dilate_mask(parse[:, 4:5], 5)
    support = (original > .15) | (out["coarse_warp"][:, 3:4] >= .03)
    editable = (1 - head) * support
    source_skin = parse[:, 2:3]
    confidence = ((source_skin - .20) / .55).clamp(0, 1)
    foreground = out["fg_occ"] * torch.lerp(confidence, torch.ones_like(confidence), scale)
    cloth = alpha * (1 - foreground) * editable
    erase = out["erase_logits"].sigmoid() * editable * original.clamp(.15, 1.)
    erase = erase.masked_fill((alpha >= .985) & (foreground <= .5), 0.)
    result = torch.lerp(torch.lerp(person, out["i_inpaint"], erase), out["shaded_cloth"], cloth)
    return result.float(), (foreground >= .5), cloth.float()


@torch.inference_mode()
def main():
    root = Path(__file__).parent
    data = root / "student-residual-probe/workspace/artifacts_archive/v30"
    freeze = json.loads((root / "input/inputs.json").read_text())
    if sha256(data / "datasets/dataset_manifest_v31_real.jsonl") != freeze["canonical_manifest_sha256"]:
        raise ValueError("The validation source is not the frozen roster")
    snapshot = Path(sys.argv[1])
    proof = json.loads((snapshot / "GITHUB_READBACK.json").read_text())
    ckpt = snapshot / "checkpoints/v31_resume.pt"
    if sha256(ckpt) != proof["sha256"]:
        raise ValueError("The Student checkpoint differs from the verified private archive")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = PFWarpTryOnV31(**state["config"], pretrained=False).eval()
    model.load_state_dict(state["ema"])
    epoch = state["epoch"]
    del state
    device = "mps"
    model = model.to(device=device, dtype=torch.float16, memory_format=torch.channels_last)
    perceptual = lpips.LPIPS(net="alex").eval().requires_grad_(False).to(device)
    garment, anchors, ink = garment_input(device)
    garment = garment.half()
    montage = Image.new("RGB", (213 * 5, 270 * 8 + 28), "#20242b")
    draw = ImageDraw.Draw(montage)
    for column, title in enumerate(("Input", "Teacher", "Original foreground", "Soft skin gate", "Strong skin gate")):
        draw.text((213 * column + 6, 7), title, "white")
    summary = {}
    for set_id, (name, shape) in enumerate((("portrait", PORTRAIT), ("closeup", LANDSCAPE))):
        loader = DataLoader(V31Pairs(data, "val", shape, 0), batch_size=1)
        if len(loader) != 55:
            raise ValueError("Frozen validation count was changed")
        metrics = defaultdict(list)
        ratios = defaultdict(list)
        for i, raw in enumerate(loader):
            batch = tensors(raw, device)
            person, pose, target, masks, semantic = (batch[k] for k in ("person", "points", "target", "mask", "semantic"))
            person, semantic = person.half(), semantic.half() / 255
            parse = F.interpolate(semantic, size=shape, mode="bilinear", align_corners=False)
            out = model(person, pose, garment, anchors, semantic)
            foreground = masks[:, 2:3] >= .5
            erase = masks[:, 3:4] >= .5
            logo = masks[:, 4:5] >= .5
            fg_count = int(foreground.sum())
            if fg_count >= 12:
                ratios["foreground_label_with_source_skin"].append(float((foreground & (parse[:, 2:3] >= .5)).sum()) / fg_count)
                ratios["foreground_label_with_erase_label"].append(float((foreground & erase).sum()) / fg_count)
            warped_ink = F.grid_sample(ink, out["sample_grid"], align_corners=False)
            examples = [person, target]
            for tag, scale in (("base", 1.), ("soft", .55), ("strong", .20)):
                rgb, occ, cloth = render(person, out, parse, scale)
                if tag == "base" and not torch.equal(rgb, out["output_rgb"].float()):
                    raise ValueError("Baseline recomposition is not exact")
                examples.append(rgb)
                a, b = [tensor[0].permute(1, 2, 0).cpu().numpy() for tensor in (rgb, target)]
                metrics[tag + "_psnr"].append(float(psnr(rgb, target)[0]))
                metrics[tag + "_ssim"].append(structural_similarity(a, b, channel_axis=2, data_range=1.))
                metrics[tag + "_lpips"].append(float(perceptual(2 * rgb - 1, 2 * target - 1).item()))
                if fg_count >= 12:
                    hits = float((foreground & occ).sum())
                    metrics[tag + "_fg_precision"].append(hits / max(1, int(occ.sum())))
                    metrics[tag + "_fg_recall"].append(hits / fg_count)
                if int(logo.sum()) >= 12:
                    shown_ink = warped_ink * cloth >= .5
                    metrics[tag + "_visible_logo_iou"].append(
                        float((shown_ink & logo).sum() / (shown_ink | logo).sum().clamp_min(1)))
            if i in (0, 6, 17, 32):
                row = (0, 6, 17, 32).index(i) + 4 * set_id
                top = row * 270 + 28
                draw.text((6, top), f"{name} holdout {i + 1}", "white")
                for column, example in enumerate(examples):
                    montage.paste(tile(example.float()), (213 * column + 4, top + 16))
        summary[name] = {name: {"mean": float(np.mean(readings)), "samples": len(readings)}
                         for name, readings in (metrics | ratios).items()}
    destination = root / "student_foreground_gate"
    destination.mkdir(exist_ok=True)
    montage.save(destination / "heldout_comparison.jpg", quality=95)
    receipt = {"epoch": epoch, "sha256": proof["sha256"], "results": summary}
    write_json(destination / "results.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
