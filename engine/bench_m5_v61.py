"""Score one local V6.1 candidate on the fixed dev-18 serving inputs."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw
from skimage.color import deltaE_ciede2000, rgb2lab
import torch

from engine.livemirror_engine import KeyframeRenderer, encode_tracked_layer, sized_maps
from engine.realtime_server import GARMENT
from training.archive import write_json
from training.fashn_v15 import FAST, garment_identity
from training.teacher_preprocessing_v60 import flat_lay
from training.real_sources_v31 import SemanticParser


ARCHIVE = Path("artifacts_archive/v60/evaluations")
DEV = ARCHIVE / "hybrid-dev18"
FAST_ADAPTER = Path("artifacts_archive/v60/checkpoints/fashn_v15_fast_lora_m5_576x384.safetensors")
OPTIONS = ("direct-pose", "coreml-pose", "layout", "compile-ops", "prune-garment", "quantize")


def rgb_file(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def lpips_distance(metric, original, candidate):
    height, width = original.shape[:2]
    ratio = min(1., 576 / max(height, width))
    size = (round(width * ratio), round(height * ratio))
    original, candidate = (cv2.resize(image, size, interpolation=cv2.INTER_AREA) if ratio < 1. else image
                           for image in (original, candidate))
    tensors = [torch.from_numpy(image.copy()).float().permute(2, 0, 1)[None] / 127.5 - 1
               for image in (original, candidate)]
    return float(metric(*tensors).item())


def compact_tracking_quality(frame, source, *, alpha16=False):
    h, w = source.shape[:2]
    mask = np.zeros((h, w), np.float32)
    transforms = [(np.float32([[1, 0, dx], [0, 1, dy]]), opacity)
                  for dx, dy, opacity in ((0., 0., 1.), (.5, -.75, 1.), (-.75, .5, .6))]

    def evaluate():
        images = []
        for transform, opacity in transforms:
            layer = frame.affine_layer(transform, (w, h))
            rgb, alpha = encode_tracked_layer(layer, mask, opacity)
            alpha = alpha[..., None].astype(np.float32) / 255.
            images.append(np.rint(rgb * alpha + source * (1. - alpha)).astype(np.uint8))
        return images

    reference = evaluate()
    frame.compact_for_tracking(source, alpha16=alpha16)
    pairs = list(zip(reference, evaluate(), strict=True))
    coverage = frame.tracking_alpha16
    return {"minimum_psnr_db": min(float(cv2.PSNR(a, b)) for a, b in pairs),
            "max_pixel_error": max(int(cv2.absdiff(a, b).max()) for a, b in pairs),
            "rgba_bytes": frame.premultiplied_rgba.nbytes, "coverage_bytes": coverage.nbytes if coverage is not None else 0}


def contact_sheet(rows, output, baseline):
    for start in range(0, len(rows), 6):
        group = rows[start:start+6]
        sheet = Image.new("RGB", (1024, 204 * len(group)), "#ededed")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(group):
            name = row["name"]
            paths = [DEV / name / "garment.png", DEV / name / "wider-source.png"]
            if baseline:
                paths += [baseline / name / "student.png"]
            paths += [output / name / "student.png"]
            for j, path in enumerate(paths):
                if j == 0:
                    with Image.open(path) as garment:
                        image = flat_lay(garment)
                else:
                    image = Image.fromarray(rgb_file(path))
                image.thumbnail((256, 180), Image.Resampling.LANCZOS)
                sheet.paste(image, (256*j + (256-image.width)//2, 204*i + 20))
            draw.text((8, 204*i+4), name + "  " + row["category"], fill="#131313")
        sheet.save(output / f"dev-{start+1:02d}-{start+len(group):02d}.jpg", quality=91)


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    lp = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
    config = {name.replace("-", "_"): getattr(args, name.replace("-", "_")) for name in OPTIONS if name != "coreml-pose"}
    config.update(pose_provider="CoreMLExecutionProvider" if args.coreml_pose else "CPUExecutionProvider",
                  yield_blocks=args.yield_blocks, detector_compute=args.detector_compute, yield_sleep_ms=args.yield_sleep_ms)
    renderer = KeyframeRenderer(".cache/v4-fashn-weights", FAST_ADAPTER, ".cache/fashn-src/src/fashn_vton", GARMENT,
                                shape=FAST, steps=3, device="mlx", hybrid_official=True, mlx_cache_limit_mib=args.cache_mib,
                                mlx_rope_scale=1.5, mlx_options=config)
    parse = renderer.semantic_parser = SemanticParser()
    began = perf_counter()
    renderer.warm_local()
    warm = perf_counter() - began
    euler = renderer.net.euler
    euler_ms = 0.
    def timed_euler(*args, **kwargs):
        nonlocal euler_ms
        start = perf_counter()
        result = euler(*args, **kwargs)
        euler_ms = (perf_counter() - start) * 1000
        return result
    renderer.net.euler = timed_euler
    rows = []
    for n in range(1, 19):
        name = f"dev-{n:02d}"
        source, target = DEV / name, args.output / name
        target.mkdir(exist_ok=True)
        metadata = json.loads((source / "inputs.json").read_text())
        rgb = rgb_file(source / "wider-source.png")
        points = np.load(source / "source-pose33.npy", allow_pickle=False)
        old_parse = parse(rgb)
        with Image.open(source / "garment.png") as garment:
            garment_id = garment_identity(garment)
        if garment_id != metadata["garment_id"]:
            raise ValueError(f"Changed dev garment for {name}")
        renderer.garment_category = lambda _: metadata["garment_category"]
        frame = renderer.make(rgb, old_parse, points, metadata["seed"], n, garment=(garment_id, source / "garment.png"))
        composite = np.round(frame.premultiplied*255 + rgb * (1-frame.alpha[..., None])).clip(0, 255).astype(np.uint8)
        Image.fromarray(composite).save(target / "student.png")
        garment_map = sized_maps(parse(composite), (rgb.shape[1], rgb.shape[0]))[..., 4] >= .55
        np.save(target / "garment-mask.npy", garment_map, allow_pickle=False)
        face = sized_maps(old_parse, (rgb.shape[1], rgb.shape[0]))
        identity = (face[..., 3] >= .52) & (face[..., 3] > face[..., 4] + .05)
        row = {"name": name, "category": metadata["garment_category"], "face_alpha": float(frame.alpha[identity].max(initial=0)),
               "mmdit_euler_ms": euler_ms, "inference_ms": frame.sample_ms, "keyframe_ms": frame.elapsed_ms, "garment_tokens": renderer.net.garment.shape[1]}
        if args.reference:
            baseline = args.reference / name
            reference = rgb_file(baseline / "student.png")
            mask = np.load(baseline / "garment-mask.npy", allow_pickle=False)
            row["paired_lpips"] = lpips_distance(lp, reference, composite)
            row["paired_garment_delta_e00"] = float(deltaE_ciede2000(rgb2lab(reference[mask]), rgb2lab(composite[mask])).mean()) if mask.any() else None
        if args.tracking_parity:
            row["tracking_parity"] = compact_tracking_quality(frame, rgb)
        rows.append(row)
        write_json(args.output / "progress.json", rows)
        print(name, f"keyframe={frame.elapsed_ms:.0f}ms model={frame.sample_ms:.0f}ms",
              f"paired_lpips={row.get('paired_lpips')} face_alpha={row['face_alpha']}", flush=True)
    stats = {}
    for key in ("mmdit_euler_ms", "inference_ms", "keyframe_ms", "garment_tokens", "paired_lpips", "paired_garment_delta_e00"):
        if values := [row[key] for row in rows if row.get(key) is not None]:
            stats[key] = {"mean": float(np.mean(values)), "median": median(values), "max": max(values)}
    pose = renderer.net.detector
    pose_session = (pose.prior if args.direct_pose else pose.pose_estimation).session_pose
    report = {"cases": rows, "statistics": stats, "config": config, "warm_seconds": warm,
              "adapter_sha256": renderer.loaded_lora_sha256, "memory": renderer.net.memory_report(),
              "pose_providers": pose_session.get_providers(), "roi_hits": getattr(pose, "hits", 0),
              "roi_fallbacks": getattr(pose, "fallbacks", 0), "face_alpha_max": max(row["face_alpha"] for row in rows)}
    contact_sheet(rows, args.output, args.reference)
    write_json(args.output / "metrics.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--yield-blocks", type=int, choices=(2, 3, 4, 8), default=4)
    cli.add_argument("--yield-sleep-ms", type=float, choices=(1., 2.))
    cli.add_argument("--tracking-parity", action="store_true",
                     help="Compare visible float32 and packed RGBA motion composites")
    cli.add_argument("--cache-mib", type=int, default=512)
    cli.add_argument("--detector-compute", choices=("cpu2", "cpu4", "ane", "gpu"), default="cpu2")
    for option in OPTIONS:
        cli.add_argument("--" + option, action="store_true")
    run(cli.parse_args())
