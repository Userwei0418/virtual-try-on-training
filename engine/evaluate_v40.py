"""Bench the two trained V4 renderers on fixed blind and wide close-up inputs."""
import argparse
import asyncio
from html import escape
import json
from pathlib import Path
from shutil import copyfile
import subprocess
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


def render_sheet(rows, destination, titles, *, tile_height=280):
    tile_w, tile_h = 213, tile_height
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
    mirror = LiveMirror(renderer, 0x45AA4433)
    key = renderer.make(source, semantics, points, mirror.seed, 1)
    mirror.current = key
    tracked = mirror.render(source, semantics, points, gray=key.gray)
    if tracked is None:
        raise RuntimeError(f"LiveMirror did not render the keyframe for {name}")
    fashn_patch = np.frombuffer(tracked[0], dtype=np.uint8).reshape(h, w, 4)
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
    if not capture.isOpened():
        capture.release()
        raise ValueError("Could not open the motion benchmark input")
    try:
        video = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
             "-video_size", "1280x720", "-framerate", "30", "-i", "pipe:0", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(folder / "both_modes_90_frames.mp4")],
            stdin=subprocess.PIPE,
        )
    except OSError:
        capture.release()
        raise
    student_state = StreamState()
    mirror = LiveMirror(renderer, 0x45AA4433)
    rows, review_frames = [], []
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
            original = Image.fromarray(rgb)
            views = [composite(original, patch).resize((640, 360)) for patch in patches]
            if index in {0, 14, 29, 44, 59, 70, 79, 89}:
                review_frames.append((f"Frame {index + 1}", [original, *views]))
            side_by_side = np.concatenate([np.asarray(view) for view in views], axis=1)
            labelled = np.zeros((720, 1280, 3), dtype=np.uint8)
            labelled[180:540] = side_by_side
            cv2.putText(labelled, "V3.1 offline", (30, 145), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
            cv2.putText(labelled, "LiveMirror", (670, 145), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
            video.stdin.write(memoryview(labelled))
    finally:
        capture.release()
        video.stdin.close()
        video_status = video.wait()
        if mirror.task is not None:
            await asyncio.gather(mirror.task, return_exceptions=True)
    if video_status:
        raise RuntimeError("Could not encode the 90-frame Chrome comparison video")
    result = {"input_sha256": sha256(clip), "original_size": [1280, 720], "frames": rows,
              "method": "sequential visual replay; browser throughput measured separately"}
    write_json(folder / "metrics.json", result)
    render_sheet(review_frames, folder / "overview.jpg",
                 ("Input", "V3.1 offline", "LiveMirror"), tile_height=154)
    return {"frames": len(rows), "frames_with_face": sum(row["face_core_pixels"] > 0 for row in rows),
            "face_alpha_max": max(max((v or 0) for v in row["face_alpha_max"]) for row in rows)}


def publish_comparison(results, blind, mesh, evaluation, closeups, destination):
    destination.mkdir(parents=True, exist_ok=True)
    scenes = ("正面", "侧身", "抬手横胸", "撞色领袖", "约 40° 侧身", "双臂交叉")
    sections = []

    def section(title, panels, closeup=False):
        figures = []
        for path, caption in panels:
            copyfile(path, destination / path.name)
            figures.append(f'<figure><figcaption>{escape(caption)}</figcaption>'
                           f'<a href="{path.name}"><img src="{path.name}" alt="{escape(caption)}"></a></figure>')
        style = ' class="closeup"' if closeup else ""
        return f'<section{style}><h2>{title}</h2><div>{"".join(figures)}</div></section>'

    static = evaluation / "static_6pose"
    for pose, name in zip(POSES, scenes, strict=True):
        measured = results["static"][pose]
        keyframe_ms = measured["fashn_keyframe_ms"]
        model_ms = measured["v31_model_ms"]
        sections.append(section(name, (
            (blind / f"{pose}.png", "原图"),
            (mesh / f"mirror-{pose}.png", "旧版 2D 网格"),
            (static / f"v31-{pose}.png", f"V3.1 离线试衣 · {model_ms:.1f} ms"),
            (static / f"livemirror-{pose}.png", f"LiveMirror 关键帧 · {keyframe_ms / 1000:.2f} s"),
            (blind / f"fashn-{pose}.png", "存档 FASHN Teacher"),
        )))
    live = evaluation / "live_closeup_gate"
    for name, source in closeups:
        title = "普通上衣近景" if name == "normal_indoor_shirt" else "宽松外套近景"
        sections.append(section(title, (
            (source, "原图"),
            (live / f"v31-{name}.png", "V3.1 离线试衣"),
            (live / f"livemirror-{name}.png", "LiveMirror 关键帧"),
        ), closeup=True))
    motion = evaluation / "motion"
    copyfile(motion / "both_modes_90_frames.mp4", destination / "motion-90-frames.mp4")
    copyfile(motion / "overview.jpg", destination / "motion-overview.jpg")
    copyfile(motion / "metrics.json", destination / "motion-metrics.json")
    write_json(destination / "metrics.json", results)
    timing = results["timing"]["576x320"]
    samples = "\n".join(sections)
    page = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>实时试衣 V4.0 盲测对比</title>
<style>
body {{ margin: 2rem auto; padding: 1rem; max-width: 82rem; background: #161c19;
        color: #edf2ee; font: 16px/1.5 system-ui, sans-serif }}
a {{ color: #c5eead }} h2 {{ margin: 1.5rem 0 .5rem }}
section div {{ display: grid; grid-template-columns: repeat(5,minmax(0,1fr)); gap: .75rem }}
.closeup div {{ grid-template-columns: repeat(3,minmax(0,1fr)) }}
figure {{ margin: 0 }} figcaption {{ margin-bottom: .4rem; font-size: .86rem }}
img {{ width: 100%; display: block; aspect-ratio: 2 / 3; object-fit: contain; background: #222926 }}
.motion video {{ width: 100%; background: #222926 }}
.closeup img {{ aspect-ratio: 16 / 9 }}
@media (max-width: 720px) {{ section div, .closeup div {{ grid-template-columns: repeat(2,minmax(0,1fr)); }} }}
</style>
<main><h1>实时试衣 V4.0 盲测对比</h1>
<p>Apple M5 FP16 离线模型 · 576×320 · p50 {timing['model_p50']:.1f} ms · p95 {timing['model_p95']:.1f} ms。
<a href="metrics.json">测量指标 JSON</a></p>
{samples}
<section class="motion"><h2>90 帧连续抬手</h2>
<video controls preload="metadata" src="motion-90-frames.mp4" aria-label="两种试衣模式的 90 帧对比"></video>
<p><a href="motion-overview.jpg">关键帧对比</a> · <a href="motion-metrics.json">逐帧指标 JSON</a></p>
</section></main></html>
"""
    (destination / "index.html").write_text(page, encoding="utf-8")


def run(args):
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    student = RealtimeEngineV30(args.student, raft_scale=args.raft_scale, synthesis_scale=args.synthesis_scale)
    if not student.semantic:
        raise ValueError("Acceptance requires a V3.1 checkpoint")
    renderer = KeyframeRenderer(args.fashn_base, args.lora, str(args.source), GARMENT,
                                remote_url=args.remote_gpu_url)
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
    closeup_inputs = (("normal_indoor_shirt", args.normal), ("wide_outerwear", args.fleece))
    for label, source in closeup_inputs:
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
              "pretrained_feature_scales": student.scales,
              "static": scores, "closeups": stats, "timing": timing(student, subjects),
              "motion": asyncio.run(motion_run(args.motion, output, student, renderer, pose, parser)),
              "visual_approval": "pending_manual_review"}
    if renderer.loaded_lora_sha256 != result["lora_sha256"]:
        raise ValueError("The visual evaluation used a different Fast-LoRA checkpoint")
    write_json(output / "acceptance_measurements.json", result)
    if args.publish_dir:
        publish_comparison(result, args.blind, args.mesh_baseline, output, closeup_inputs, args.publish_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student", type=Path, default=V31_WEIGHTS)
    p.add_argument("--fashn-base", type=Path, default=Path(".cache/v4-fashn-weights"))
    p.add_argument("--remote-gpu-url", help="Use the same FASHN worker exercised by Chrome")
    p.add_argument("--source", type=Path, default=Path(".cache/fashn-src/src/fashn_vton"))
    p.add_argument("--lora", type=Path, default=Path("artifacts_archive/v30/checkpoints/fashn_v15_fast_lora.safetensors"))
    p.add_argument("--output", type=Path, default=Path("artifacts_archive/v40/evaluations"))
    p.add_argument("--blind", type=Path, default=Path("artifacts_archive/datasets/blind_test_6"))
    p.add_argument("--mesh-baseline", type=Path, default=Path("dist/benchmark/neural-inputs"))
    p.add_argument("--publish-dir", type=Path)
    p.add_argument("--normal", type=Path, required=True)
    p.add_argument("--fleece", type=Path, required=True)
    p.add_argument("--motion", type=Path, default=Path("artifacts_archive/v40/evaluations/live_closeup_gate/raise_forearms_720p.mp4"))
    p.add_argument("--raft-scale", type=float, choices=(.5, 1.))
    p.add_argument("--synthesis-scale", type=float, choices=(.5, 1.))
    run(p.parse_args())
