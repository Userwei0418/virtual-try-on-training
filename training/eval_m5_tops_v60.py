"""Compare each M5 checkpoint with Step-1250 on a frozen two-canvas dev suite."""

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import cv2
import lpips
import mlx.core as mx
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
import torch

from engine.fashn_mlx import MlxFashn, local_pose_detector
from engine.livemirror_engine import sized_maps
from training.archive import read_lines, sha256, write_json
from training.evaluate_agnostic_v52 import psnr
from training.evaluate_hybrid_v60 import fixtures, model_image, panel
from training.evaluate_teacher_v60_reference import composite_for_reference, open_image, paste_raw
from training.fashn_v15 import BASE_SHA256, FAST, NATIVE, pack_noise, upstream
from training.garment_shape_v60 import garment_shape
from training.hybrid_teacher_v60 import HybridConditioner
from training.plan_pairs_v60 import PLAN
from training.real_sources_v31 import SemanticParser
from training.teacher_v60 import fidelity


BASELINE = Path("artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors")
CANVASES = {"native": NATIVE, "serving": FAST}


def read(path):
    return json.loads(path.read_text())


def model_metrics(raw, reference, old_size, region, maps, cloth, metric):
    slices = np.s_[region[1]:region[3], region[0]:region[2]]
    use = np.zeros(old_size[::-1], dtype=bool)
    use[slices] = True
    fabric = use & (maps[..., 4] >= .55)
    cloth_pixels = int(fabric.sum())
    try:
        garment_distance, garment_color = fidelity(raw, fabric, cloth, metric, "cpu")
    except ValueError:
        garment_distance = garment_color = None
    comparison = {"garment_lpips": garment_distance, "garment_delta_e": garment_color,
                  "visible_cloth_pixels": cloth_pixels}
    images = [reference[slices], raw[slices]]
    tensors = [torch.from_numpy(pixels.copy()).float().permute(2, 0, 1)[None]/127.5-1 for pixels in images]
    comparison.update(lpips=float(metric(*tensors).item()), psnr_db=psnr(reference, raw, use),
                      ssim=float(structural_similarity(*images, channel_axis=-1, data_range=255)))
    return comparison


def aggregate(rows):
    metrics = ("lpips", "psnr_db", "ssim", "garment_lpips", "garment_delta_e", "model_seconds")
    numbers = {key: [row[key] for row in rows if row.get(key) is not None] for key in metrics}
    return {"count": len(rows), **{key: median(values) if values else None for key, values in numbers.items()},
            "fabric_metric_cases": len(numbers["garment_delta_e"]),
            "face_alpha_nonzero": sum(row["face_alpha"] != 0 for row in rows),
            "black_wedge_nonzero": sum(row["top_black_wedge_pixels"] != 0 for row in rows),
            "strong_structure_failures": sum(bool(row["structure_failures"]) for row in rows)}


def model_and_preprocessor(args, garment, canvas, adapter, *, rope_scale=1.):
    _, pose, _ = upstream(str(args.source))
    parser = SemanticParser()
    prep = HybridConditioner(parser, local_pose_detector(pose, args.weights), str(args.source))
    runtime = MlxFashn(args.weights, garment, str(args.source), lora=adapter, load_pose_detector=False,
                       shape=canvas, cache_limit_mib=getattr(args, "cache_limit_mib", 768), rope_scale=rope_scale)
    return runtime, prep, parser


def generate(runtime, prep, case, cloth, seed, shape, *, steps=3):
    scene, hint, cloth_pixels, cloth_hint, padding = prep.canvas(case, cloth, shape)
    noise = pack_noise([seed], shape, "cpu", torch.float32).numpy()
    fingerprint = digest()
    for item in (noise, scene, hint, cloth_pixels, cloth_hint):
        fingerprint.update(item.tobytes())
    tokens = runtime.patch(runtime.pixels(np.concatenate((cloth_pixels, cloth_hint), -1)[None]), "garment_embedder")
    start = perf_counter()
    result = runtime.euler(mx.array(noise.transpose(0, 2, 3, 1), dtype=mx.float16), runtime.pixels(scene[None]),
                           runtime.pixels(hint[None]), runtime.utils.get_rf_schedule(steps, mu=1.5), garment=tokens, guidance=1.)
    seconds = perf_counter()-start
    left, top, right, bottom = case["roi"]
    roi, _ = model_image(runtime, result, padding, (right-left, bottom-top))
    return roi, seconds, fingerprint.hexdigest()


@torch.inference_mode()
def eval_dev(args, jobs):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Pinned base checkpoint mismatch")
    reference_root = args.archive / "evaluations/hybrid-dev18"
    args.output.mkdir(parents=True, exist_ok=True)
    shape = CANVASES[args.canvas]
    adapter_hash = sha256(args.adapter)
    cached_native = shape == NATIVE and adapter_hash == sha256(BASELINE)
    metric = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
    default = open_image(reference_root / jobs[0][0] / "garment.png", "RGBA")
    if cached_native:
        parser = SemanticParser()
    else:
        runtime, prep, parser = model_and_preprocessor(args, default, shape, args.adapter, rope_scale=args.rope_scale)
    results = []
    for name, row, _, garment_path in jobs:
        reference = reference_root / name
        teacher_receipt = read(reference / "teacher.json")
        metadata = read(reference / "inputs.json")
        if (metadata["garment_id"] != row["garment_id"] or metadata["seed"] != row["seed"]
                or sha256(reference / "teacher-raw.png") != teacher_receipt["raw_sha256"]
                or sha256(garment_path) != row["garment_sha256"]):
            raise ValueError(f"Dev conditioning mismatch for {name}")
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        receipt_path = folder / "result.json"
        if receipt_path.is_file():
            receipt = read(receipt_path)
            if (receipt["adapter_sha256"] != adapter_hash or receipt["canvas_hw"] != list(shape)
                    or receipt.get("steps", 3) != args.steps
                    or receipt.get("rope_scale", 1.) != args.rope_scale
                    or receipt.get("preserve_hem", False) != args.preserve_hem
                    or receipt["teacher_raw_sha256"] != teacher_receipt["raw_sha256"]):
                raise ValueError(f"Cached eval has different provenance: {receipt_path}")
        else:
            source = open_image(reference / "wider-source.png", "RGB")
            rgb = np.asarray(source)
            teacher = np.asarray(open_image(reference / "teacher-raw.png", "RGB"))
            cloth = open_image(garment_path, "RGBA")
            if cached_native:
                recorded = read(reference / f"student{args.steps}.json")
                for kind in ("raw", "composite"):
                    if sha256(reference / f"student{args.steps}-{kind}.png") != recorded[f"{kind}_sha256"]:
                        raise ValueError(f"Changed frozen native baseline {name} {kind}")
                raw = np.asarray(open_image(reference / f"student{args.steps}-raw.png", "RGB"))
                final = np.asarray(open_image(reference / f"student{args.steps}-composite.png", "RGB"))
                qc, model_seconds = recorded["qc"], recorded["model_seconds"]
                condition, structure = recorded["conditioning_sha256"], recorded["shape"]["composite"]
                maps = sized_maps(parser(raw), source.size)
            else:
                points = np.load(reference / "source-pose33.npy", allow_pickle=False)
                # Keep the held-out reference conditioning fixed across adapters.
                case = prep.prepare(rgb, points, row["garment_category"], known_outerwear=metadata["known_old_outerwear"],
                                    preserve_hem=args.preserve_hem)
                if not args.preserve_hem and list(case["roi"]) != teacher_receipt["roi_ltrb"]:
                    raise ValueError(f"Teacher and student ROI differ for {name}")
                roi, model_seconds, condition = generate(runtime, prep, case, cloth, row["seed"], shape, steps=args.steps)
                if shape == NATIVE and condition != teacher_receipt["conditioning_sha256"]:
                    raise ValueError(f"Native baseline conditioning differs for {name}")
                raw = paste_raw(case, roi)
                maps = sized_maps(parser(raw), source.size)
                final, _, _, qc = composite_for_reference("R4" if case["contour_erasure"] else "R1", case, raw, roi, parser, maps)
                structure = garment_shape(case, sized_maps(parser(final), source.size), row["garment_category"])
            receipt = {"name": name, "category": row["garment_category"], "seed": row["seed"], "canvas_hw": shape,
                       "steps": args.steps, "rope_scale": args.rope_scale, "preserve_hem": args.preserve_hem,
                       "adapter_sha256": adapter_hash, "teacher_raw_sha256": teacher_receipt["raw_sha256"],
                       "conditioning_sha256": condition, "model_seconds": model_seconds,
                       "face_alpha": qc["face_alpha"], "top_black_wedge_pixels": qc["top_black_wedge_pixels"],
                       "structure_failures": structure.get("strong_mismatch_reasons", []), "baseline_cached": cached_native,
                       **model_metrics(raw, teacher, source.size, teacher_receipt["roi_ltrb"], maps, cloth, metric)}
            cloth.save(folder / "garment.png")
            source.save(folder / "person.png")
            Image.fromarray(teacher).save(folder / "teacher.png")
            Image.fromarray(raw).save(folder / "student-raw.png")
            Image.fromarray(final).save(folder / "student.png")
            receipt["output_sha256"] = sha256(folder / "student.png")
            write_json(receipt_path, receipt)
            if not cached_native:
                mx.clear_cache()
        results.append(receipt)
        write_json(args.output / "metrics.json", {"canvas_hw": shape, "adapter_sha256": adapter_hash, "steps": args.steps,
            "rope_scale": args.rope_scale, "preserve_hem": args.preserve_hem,
            "complete": len(results) == len(jobs), "aggregate_median": aggregate(results), "cases": results})
        print(f"{args.canvas} {name}: LPIPS {receipt['lpips']:.4f} in {receipt['model_seconds']:.2f}s", flush=True)
    for first in range(0, len(jobs), 6):
        panel(args.output, [name for name, *_ in jobs[first:first+6]], f"dev-{first+1:02d}-{first+6:02d}.jpg",
              (("Garment", "garment.png"), ("Source", "person.png"), ("Native Teacher raw", "teacher.png"),
               (f"{args.steps}-step raw", "student-raw.png"), (f"{args.steps}-step composite", "student.png")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--canvas", choices=tuple(CANVASES), required=True)
    cli.add_argument("--adapter", type=Path, default=BASELINE)
    cli.add_argument("--steps", type=int, choices=(3, 4), default=3)
    cli.add_argument("--rope-scale", type=float, choices=(1., 1.5), default=1.)
    cli.add_argument("--cache-limit-mib", type=int, default=768)
    cli.add_argument("--preserve-hem", action="store_true", help="Use the current serving ROI with the frozen comparison region")
    for name, path in {"weights": ".cache/v4-fashn-weights", "source": ".cache/fashn-src/src/fashn_vton",
                       "archive": "artifacts_archive/v60", "garments": "data/garments_v60", "people": "artifacts_archive/v53"}.items():
        cli.add_argument(f"--{name}", type=Path, default=Path(path))
    args = cli.parse_args()
    if args.canvas == "native" and (args.rope_scale != 1. or args.preserve_hem):
        cli.error("The pinned native comparison uses its original ROI and RoPE 1.0")
    config = SimpleNamespace(group="dev", archive=args.archive, people=args.people, garments=args.garments)
    dev = fixtures(config, read_lines(args.archive / PLAN))
    eval_dev(args, dev)
