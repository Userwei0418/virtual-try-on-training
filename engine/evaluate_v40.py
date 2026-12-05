"""Bench the two trained V4 renderers on fixed blind and wide close-up inputs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw
import torch

from engine.evaluate_student import POSES, compare
from engine.livemirror_engine import KeyframeRenderer, face_keepout, semantic_pose, sized_maps
from engine.realtime_server import GARMENT, StreamState
from engine.realtime_v30 import RealtimeEngineV30, V31_WEIGHTS, warmup_pose
from training.archive import sha256, write_json
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import PoseReader
from training.teacher_v30 import restore_pose


def composite(original, rgba):
    edit = Image.fromarray(rgba, "RGBA").resize(original.size, Image.Resampling.BILINEAR)
    return Image.alpha_composite(original.convert("RGBA"), edit).convert("RGB")


def render_sheet(rows, destination, titles):
    tile_w, tile_h = 213, 280
    canvas = Image.new("RGB", (tile_w * len(titles), tile_h * len(rows) + 26), "#20242a")
    draw = ImageDraw.Draw(canvas)
    for x, label in enumerate(titles):
        draw.text((x * tile_w + 8, 6), label, fill="white")
    for y, (name, tiles) in enumerate(rows):
        top = 26 + y * tile_h
        draw.text((8, top + 2), name, fill="#e4ecf3")
        for x, tile in enumerate(tiles):
            detail = tile.copy().convert("RGB")
            detail.thumbnail((tile_w - 10, tile_h - 23), Image.Resampling.LANCZOS)
            canvas.paste(detail, (x * tile_w + (tile_w - detail.width) // 2, top + 18))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, quality=95)


def floating_image(tensor):
    value = tensor[0].float().clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(value[..., 0] if value.shape[2] == 1 else value)


def model_inputs(path, detect, parser):
    photo = Image.open(path).convert("RGB")
    points = restore_pose(np.asarray(photo), detect)
    shape = (576, 320) if photo.width >= photo.height else (384, 576)
    resized = np.array(photo.resize(shape, Image.Resampling.BILINEAR), copy=True)
    parse = parser(resized)
    if points is None or points[11:13, 3].min() < .35:
        points = semantic_pose(parse)
        if points is None:
            raise ValueError(f"Could not establish a visible person for {path.name}")
    return photo, resized, points, parse


def patch_from_key(key):
    rgb = np.divide(key.premultiplied, np.maximum(key.alpha[..., None], 1e-5))
    return np.round(np.clip(np.concatenate((rgb, key.alpha[..., None]), 2), 0, 1) * 255).astype(np.uint8)


def run_case(path, expected, name, output, student, renderer, pose, parser, lp):
    original, source, points, semantics = model_inputs(path, pose, parser)
    h, w = source.shape[:2]
    state = StreamState()
    rgba, model_ms, total_ms = student.infer(source, points, state, semantics)
    student_patch = np.frombuffer(rgba, dtype=np.uint8).reshape(h, w, 4)
    with torch.inference_mode():
        layers = student.predict(source, points, StreamState(), 1., semantics)
    key = renderer.make(source, semantics, points, 0x45AA4433, 1)
    fashn_patch = patch_from_key(key)
    output.mkdir(exist_ok=True, parents=True)
    student_rgb = composite(original, student_patch)
    fashn_rgb = composite(original, fashn_patch)
    student_rgb.save(output / f"v31-{name}.png")
    fashn_rgb.save(output / f"livemirror-{name}.png")
    face = face_keepout(sized_maps(semantics, (w, h))) == 1
    def max_face(patch):
        return float(patch[..., 3][face].max() / 255) if face.any() else None

    stats = {"native_input": [original.width, original.height], "model_shape": [w, h],
             "v31_model_ms": model_ms, "v31_total_ms": total_ms, "fashn_keyframe_ms": key.elapsed_ms,
             "input_sha256": sha256(path), "face_core_pixels": int(face.sum()),
             "v31_face_core_max_alpha": max_face(student_patch), "fashn_face_core_max_alpha": max_face(fashn_patch)}
    render_sheet([(name, [floating_image(layers["warped_rgb"]), floating_image(layers["shading"] / 1.4),
                         floating_image(layers["fg_occ"]), floating_image(layers["edit_alpha"]),
                         Image.fromarray(fashn_patch[..., 3]), Image.fromarray(np.uint8(face) * 255)])],
                 output / f"layers-{name}.jpg",
                 ("Warp", "Shading", "Forearm", "V3.1 alpha", "FASHN alpha", "Face and hair"))
    tiles = [original, student_rgb, fashn_rgb]
    if expected and expected.is_file():
        truth = Image.open(expected).convert("RGB").resize(original.size)
        stats["v31"] = compare(student_rgb, truth, lp)
        stats["fashn"] = compare(fashn_rgb, truth, lp)
        tiles.append(truth)
    return (name, tiles), stats


def timing(engine, samples=90):
    out = {}
    for w, h in ((576, 320), (384, 576)):
        points = warmup_pose()
        seed = np.random.default_rng(81)
        rgb = seed.integers(0, 256, (h, w, 3), dtype=np.uint8)
        semantic = np.zeros((6, 54, 96) if w > h else (6, 96, 64), dtype=np.float32)
        semantic[4, semantic.shape[1] // 2:] = 1
        semantic[0] = 1 - semantic[4]
        state = StreamState()
        samples_ms = [engine.infer(rgb, points, state, semantic)[1] for _ in range(samples + 5)][5:]
        p50, p95 = np.percentile(samples_ms, (50, 95)).tolist()
        out[f"{w}x{h}"] = {"sample_count": samples, "model_p50": p50, "model_p95": p95}
    return out


def run(args):
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    student = RealtimeEngineV30(args.student)
    if not student.semantic:
        raise ValueError("Acceptance requires a V3.1 checkpoint")
    renderer = KeyframeRenderer(args.fashn_base, args.lora, str(args.source), GARMENT)
    if not renderer.ready():
        raise FileNotFoundError("A trained Fast-LoRA checkpoint is required for acceptance")
    pose, parser = PoseReader(), SemanticParser()
    perceptual = lpips.LPIPS(net="alex").eval().requires_grad_(False)
    scores, tiles = {}, []
    for label in POSES:
        row, metrics = run_case(args.blind / f"{label}.png", args.blind / f"fashn-{label}.png", label,
                                output / "static_6pose", student, renderer, pose, parser, perceptual)
        tiles.append(row)
        scores[label] = metrics
    render_sheet(tiles, output / "static_6pose/overview.jpg",
                 ("Input", "V3.1 offline", "FASHN keyframe", "Archived FASHN Teacher"))
    closeups, stats = [], {}
    for label, source in (("normal_indoor_shirt", args.normal), ("wide_outerwear", args.fleece)):
        if Image.open(source).size != (1280, 720):
            raise ValueError(f"{label} must be a 1280x720 real-person close-up")
        row, metrics = run_case(source, None, label, output / "live_closeup_gate",
                                student, renderer, pose, parser, perceptual)
        closeups.append(row)
        stats[label] = metrics
    render_sheet(closeups, output / "live_closeup_gate/overview.jpg", ("Input", "V3.1 offline", "FASHN keyframe"))
    result = {"student_sha256": sha256(args.student), "lora_sha256": sha256(args.lora),
              "static": scores, "closeups": stats, "timing": timing(student),
              "visual_approval": "pending_manual_review"}
    write_json(output / "acceptance_measurements.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student", type=Path, default=V31_WEIGHTS)
    p.add_argument("--fashn-base", type=Path, default=Path(".cache/v4-fashn-weights"))
    p.add_argument("--source", type=Path, default=Path(".cache/fashn-src/src/fashn_vton"))
    p.add_argument("--lora", type=Path, default=Path("artifacts_archive/v30/checkpoints/fashn_v15_fast_lora.safetensors"))
    p.add_argument("--output", type=Path, default=Path("artifacts_archive/v40/evaluations"))
    p.add_argument("--blind", type=Path, default=Path("artifacts_archive/datasets/blind_test_6"))
    p.add_argument("--normal", type=Path, required=True)
    p.add_argument("--fleece", type=Path, required=True)
    run(p.parse_args())
