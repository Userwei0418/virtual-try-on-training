"""Bench the two trained V4 renderers on fixed blind and wide close-up inputs."""
import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw
import torch

from engine.evaluate_student import POSES, compare
from engine.livemirror_engine import KeyframeRenderer, LiveMirror, face_keepout, forearm_keepout, semantic_pose, sized_maps
from engine.realtime_server import GARMENT, StreamState
from engine.realtime_v30 import RealtimeEngineV30, V31_WEIGHTS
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


def timing(engine, subjects, samples=90):
    out = {}
    for source, rgb, points, semantic in subjects:
        h, w = rgb.shape[:2]
        state = StreamState()
        samples_ms = [engine.infer(rgb, points, state, semantic)[1] for _ in range(samples + 5)][5:]
        p50, p95 = np.percentile(samples_ms, (50, 95)).tolist()
        out[f"{w}x{h}"] = {"sample_count": samples, "model_p50": p50, "model_p95": p95, "source": source.name}
    return out


async def motion_run(clip, output, student, renderer, pose, parser):
    capture = cv2.VideoCapture(str(clip))
    folder = output / "motion"
    folder.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(folder / "both_modes_90_frames.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30., (1280, 720))
    if not capture.isOpened() or not video.isOpened():
        capture.release()
        video.release()
        raise ValueError("Could not open the motion benchmark input or output")
    student_state = StreamState()
    mirror = LiveMirror(renderer, 0x45AA4433)
    rows = []
    try:
        for index in range(90):
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (720, 1280):
                raise ValueError(f"Motion gate requires 90 consecutive 1280x720 frames; stopped at {index}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            source = cv2.resize(rgb, (576, 320), interpolation=cv2.INTER_AREA)
            semantics = parser(source)
            points = restore_pose(source, pose)
            if points is None or points[11:13, 3].min() < .35:
                points = semantic_pose(semantics)
            if points is None:
                raise ValueError(f"No visible motion anchor on frame {index}")
            student_bytes, model_ms, _ = student.infer(source, points, student_state, semantics)
            if mirror.current is None:
                mirror.current = renderer.make(source, semantics, points, mirror.seed, index)
                mirror.last_request = perf_counter()
            mirror.submit(source, semantics, points, index)
            tracking = await asyncio.to_thread(mirror.render, source, semantics, points)
            live_bytes = tracking[0] if tracking else student_bytes
            patches = [np.frombuffer(value, np.uint8).reshape(320, 576, 4) for value in (student_bytes, live_bytes)]
            face = face_keepout(sized_maps(semantics, (576, 320))) == 1.
            arm = forearm_keepout(semantics, points, 576, 320)
            rows.append({"frame": index, "student_ms": model_ms,
                         "live_source": "fashn_optical_flow" if tracking else "v31_fallback",
                         "live_tracking_ms": tracking[1] if tracking else None,
                         "face_core_pixels": int(face.sum()),
                         "face_alpha_max": [int(patch[..., 3][face].max()) if face.any() else None for patch in patches],
                         "protected_forearm_pixels": int((arm >= .999).sum()) if arm is not None else 0})
            views = [composite(Image.fromarray(rgb), patch).resize((640, 360)) for patch in patches]
            side_by_side = np.concatenate([np.asarray(view) for view in views], axis=1)
            labelled = np.zeros((720, 1280, 3), dtype=np.uint8)
            labelled[180:540] = side_by_side
            cv2.putText(labelled, "V3.1 offline", (30, 145), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
            cv2.putText(labelled, "LiveMirror", (670, 145), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
            video.write(cv2.cvtColor(labelled, cv2.COLOR_RGB2BGR))
    finally:
        capture.release()
        video.release()
        if mirror.task is not None:
            await asyncio.gather(mirror.task, return_exceptions=True)
    result = {"input_sha256": sha256(clip), "original_size": [1280, 720], "frames": rows,
              "method": "sequential visual replay; browser throughput measured separately"}
    write_json(folder / "metrics.json", result)
    return {"frames": len(rows), "frames_with_face": sum(row["face_core_pixels"] > 0 for row in rows),
            "face_alpha_max": max(max((v or 0) for v in row["face_alpha_max"]) for row in rows)}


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
    subjects = [(path, *model_inputs(path, pose, parser)[1:])
                for path in (args.normal, args.blind / "front.png")]
    result = {"student_sha256": sha256(args.student), "lora_sha256": sha256(args.lora),
              "static": scores, "closeups": stats, "timing": timing(student, subjects),
              "motion": asyncio.run(motion_run(args.motion, output, student, renderer, pose, parser)),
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
    p.add_argument("--motion", type=Path, default=Path("artifacts_archive/v40/evaluations/live_closeup_gate/raise_forearms_720p.mp4"))
    run(p.parse_args())
