"""Fit the five outer-garment UV prior constants on the training split only."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import differential_evolution
import torch
from torch.nn import functional as F

from training.archive import write_json
from training.coordinates import canonical_garment, canonical_garment_anchors
from training.dataset_v30 import LANDSCAPE, PORTRAIT, TeacherPairsV30, tensors
from training.pose_and_losses import UV_PRIOR_V30, compute_uv_prior_v30, pose_geometry_v30

GARMENT = Path("dist/assets/field-tee-photo.png")
PARAMETERS = ("k_top", "k_bot", "k_ytop", "k_ybot", "k_yaw")
BOUNDS = ((.46, 1.24), (.40, 1.18), (-.32, .27), (.77, 2.45), (-.35, .43))


def garment_input(device):
    with Image.open(GARMENT) as raw:
        image = canonical_garment(raw)
    cloth = torch.as_tensor(np.array(image), device=device).permute(2, 0, 1)[None].float() / 255
    anchors = torch.as_tensor(canonical_garment_anchors(image), device=device)
    r, g, b, a = cloth.unbind(1)
    logo = ((r > .33) & (r > 1.37 * g) & (g > 1.22 * b) & (a > .58))[:, None].float()
    return cloth, anchors, logo


def mask_iou(predicted, target):
    predicted, target = predicted > .5, target > .5
    numerator = (predicted & target).sum(dim=(1, 2, 3))
    denominator = (predicted | target).sum(dim=(1, 2, 3))
    return numerator / denominator.clamp_min(1)


def preview(images, path, headers=("Input", "Teacher", "Default prior", "Calibrated prior", "Teacher / prior ink")):
    scales = [(180, 270), (264, 147)]
    canvas = Image.new("RGB", (5 * (max(w for w, _ in scales) + 12), 32 + (270 + 12) * len(images)), "#20242b")
    draw = ImageDraw.Draw(canvas)
    step = canvas.width // 5
    for col, value in enumerate(headers):
        draw.text((col * step + 5, 8), value, fill="white")
    for row, (tiles, label) in enumerate(images):
        top = 32 + row * 282
        draw.text((6, top - 9), label, fill="#d8e5ed")
        for col, tile in enumerate(tiles):
            h, w = tile.shape[-2:]
            array = tile.detach().clamp(0, 1).mul(255).round().byte().cpu().permute(1, 2, 0).numpy()
            img = Image.fromarray(array)
            img.thumbnail(scales[int(w > h)], Image.Resampling.LANCZOS)
            canvas.paste(img, (col * step + 5, top + 6))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=94)


@torch.inference_mode()
def fit(archive, device, samples=100, dataset_type=TeacherPairsV30, output_suffix=""):
    torch.manual_seed(20261205)
    cloth, anchors, logo = garment_input(device)
    textures = torch.cat((cloth, logo), 1)
    groups, audit = [], []
    for shape, scale in ((PORTRAIT, (144, 96)), (LANDSCAPE, (80, 144))):
        data = dataset_type(archive, "train", shape)
        pick = torch.randperm(len(data), generator=torch.Generator().manual_seed(811)).tolist()[:samples]
        cases = []
        for position, index in enumerate(pick):
            style = position % 3
            row = data[(index, style, 12349 + position, False)]
            if int((row["mask"][4] > 127).sum()) > 12:
                cases.append((row, data.rows[index]["sample_id"]))
        if len(cases) < min(12, samples // 2):
            raise ValueError(f"Too few usable training ink masks for {shape}: {len(cases)}")
        pack = tensors(torch.utils.data.default_collate([row for row, _ in cases]), device)
        points = pack["points"]
        uv_geometry = pose_geometry_v30(points, *scale)
        labels = (F.interpolate(pack["mask"][:, [1, 4]], size=scale, mode="area") > .5).float()
        groups.append((points, uv_geometry, scale, labels))
        for index in [0, len(cases) // 2]:
            audit.append((shape, {key: pack[key][index:index + 1] for key in ("person", "target", "mask", "points")},
                          cases[index][1]))

    def statistics(params, full=False):
        metrics = []
        coeff = torch.as_tensor(params, dtype=torch.float32, device=device)
        for points, geometry, scale, truth in groups:
            grid = compute_uv_prior_v30(points, anchors, *scale, geometry=geometry, coefficients=coeff)
            masks = F.grid_sample(textures[:, [3, 4]].expand(len(points), -1, -1, -1), grid, align_corners=False)
            fabric_iou = mask_iou(masks[:, :1], truth[:, :1])
            ink_iou = mask_iou(masks[:, 1:], truth[:, 1:])
            if full:
                logo_true, logo_warp = truth[:, 1] > .5, masks[:, 1] > .5
                area_true = logo_true.sum(dim=(1, 2)).clamp_min(1)
                area_warp = logo_warp.sum(dim=(1, 2))
                y, x = torch.meshgrid(torch.linspace(0, 1, scale[0], device=device),
                                      torch.linspace(0, 1, scale[1], device=device), indexing="ij")
                xy = torch.stack((x, y), 0)[None]
                t = (logo_true[:, None] * xy).sum(dim=(2, 3)) / area_true[:, None]
                q = (logo_warp[:, None] * xy).sum(dim=(2, 3)) / area_warp.clamp_min(1)[:, None]
                metrics.append({"samples": len(points), "fabric_iou": float(fabric_iou.mean()),
                                "logo_iou": float(ink_iou.mean()),
                                "median_relative_logo_area_error": float(((area_warp / area_true) - 1).abs().median()),
                                "median_logo_center_frame_error": float(torch.linalg.vector_norm(t - q, dim=1).median())})
            else:
                metrics.append(fabric_iou.mean() + 2 * ink_iou.mean())
        return metrics if full else -float(torch.stack(metrics).mean())

    initial = tuple(UV_PRIOR_V30)
    result = differential_evolution(statistics, BOUNDS, x0=initial, seed=17, maxiter=12,
                                    popsize=6, polish=False, tol=.004)
    fitted = tuple(map(float, result.x)) if result.fun < statistics(initial) else initial
    details = {"source_split": "train", "objective": "fabric_IoU + 2 * logo_IoU",
               "default": dict(zip(PARAMETERS, initial)), "fitted": dict(zip(PARAMETERS, fitted)),
               "before": dict(zip(("portrait", "landscape"), statistics(initial, full=True))),
               "after": dict(zip(("portrait", "landscape"), statistics(fitted, full=True))),
               "objective_before": -statistics(initial), "objective_after": -statistics(fitted)}
    output = archive / "evaluations/preflight"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"uv_prior_calibration{output_suffix}.json", details)
    images = []
    for shape, fields, name in audit:
        person, points = fields["person"], fields["points"]
        warps = []
        for coef in (initial, fitted):
            grid = compute_uv_prior_v30(points, anchors, *shape, coefficients=coef)
            warp = F.grid_sample(textures, grid, align_corners=False)
            warps.append((torch.lerp(person, warp[:, :3], warp[:, 3:4]), warp[:, 4:]))
        truth_ink = fields["mask"][:, 4:]
        ink_overlay = torch.cat((truth_ink, warps[1][1], torch.zeros_like(truth_ink)), 1)
        images.append(([value[0] for value in (person, fields["target"], warps[0][0], warps[1][0], ink_overlay)], name))
    preview(images, output / f"uv_prior_calibration_check{output_suffix}.jpg")
    print(f"V3 calibration fabric+2×ink IoU {-statistics(initial):.4f} -> {-statistics(fitted):.4f}", flush=True)
    return fitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive/v30"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(5)
    fit(args.archive, args.device, args.samples)
