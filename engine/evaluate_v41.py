"""Compare V4.1's top-anchored FASHN keyframes on the fixed real-camera fixtures."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from engine.evaluate_v40 import POSES, composite, model_inputs, render_sheet
from engine.livemirror_engine import KeyframeRenderer, LiveMirror, face_keepout, sized_maps, visible_roi
from engine.realtime_server import GARMENT
from training.archive import sha256, write_json
from training.fashn_v15 import NATIVE, fit_canvas
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import PoseReader

CLOSEUPS = ("normal_indoor_shirt", "wide_outerwear")
SEED = 0x45AA4433


def case(renderer, source, parser, detector, anchor, destination):
    original, rgb, points, semantic = model_inputs(source, detector, parser)
    h, w = rgb.shape[:2]
    roi = visible_roi(semantic, points, w, h)
    left, top, right, bottom = roi
    renderer.anchor_near_top = anchor
    anchored = anchor and top <= .04 * h
    crop = rgb[top:bottom, left:right]
    _, canvas = fit_canvas(crop, NATIVE, top_anchored=anchored)
    mirror = LiveMirror(renderer, SEED)
    start = perf_counter()
    mirror.current = renderer.make(rgb, semantic, points, SEED, 1)
    rendered = mirror.render(rgb, semantic, points, gray=mirror.current.gray)
    if rendered is None:
        raise RuntimeError("LiveMirror did not return a protected full-frame layer")
    patch = np.frombuffer(rendered[0], dtype=np.uint8).reshape(h, w, 4)
    edit = composite(original, patch)
    if edit.size != original.size:
        raise ValueError("Compositor changed the camera frame size")
    edit.save(destination)
    face = face_keepout(sized_maps(semantic, (w, h))) == 1
    return original, edit, {
        "source_sha256": sha256(source), "native_input": list(original.size), "internal_frame": [w, h],
        "full_frame_composite": True, "roi": list(roi), "canvas_region": list(canvas), "top_anchored": anchored,
        "face_core_pixels": int(face.sum()), "face_core_max_alpha": int(patch[..., 3][face].max()) if face.any() else None,
        "generator_ms": mirror.current.elapsed_ms, "total_ms": (perf_counter() - start) * 1000,
        "keyframe_backend": renderer.last_backend, "pose_aligned": mirror.current.pose_aligned,
    }


def run(args):
    cv2.setNumThreads(1)
    archive = args.archive
    v40 = archive / "v40"
    output = v40 / "evaluations/v41"
    output.mkdir(parents=True, exist_ok=True)
    lora = v40 / "checkpoints/fashn_v15_fast_lora.safetensors"
    renderer = KeyframeRenderer(args.base, lora, str(args.source), GARMENT, remote_url=args.worker,
                                anchor_near_top=True, remote_timeout=args.remote_timeout)
    detector, parser = PoseReader(), SemanticParser()
    blind = archive / "datasets/blind_test_6"
    closeups = v40 / "evaluations/live_closeup_gate"
    metrics, portrait, wide = {}, [], []
    cases = CLOSEUPS if args.closeups_only else (*CLOSEUPS, *POSES)
    if args.closeups_only:
        import json
        previous = json.loads((output / "visual_measurements.json").read_text())
        if previous["adapter_sha256"] != sha256(lora):
            raise ValueError("The existing blind poses belong to a different adapter")
        metrics.update(previous["cases"])
    for name in cases:
        source = closeups / f"{name}.jpg" if name in CLOSEUPS else blind / f"{name}.png"
        original, changed, result = case(renderer, source, parser, detector, True, output / f"{name}-v41.png")
        metrics[name] = result
        if name in CLOSEUPS:
            _, centered, baseline = case(renderer, source, parser, detector, False, output / f"{name}-centered.png")
            result["centered_comparison"] = baseline
            wide.append((name, [original, centered, changed]))
        else:
            with Image.open(blind / f"fashn-{name}.png") as expected:
                portrait.append((name, [original, changed, expected.convert("RGB")]))
        print(f"{name} {renderer.last_backend} {result['generator_ms']:.1f} ms, canvas top {result['canvas_region'][1]}", flush=True)
    if portrait:
        render_sheet(portrait, output / "blind_overview.jpg", ("Input", "V4.1 Fast-LoRA", "20-step Teacher"))
    render_sheet(wide, output / "closeup_overview.jpg", ("Input", "Centered padding", "V4.1 top padding"), tile_height=154)
    write_json(output / "visual_measurements.json", {
        "adapter_sha256": sha256(lora), "seed": SEED, "cases": metrics, "model_canvas": list(reversed(NATIVE)),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive"))
    parser.add_argument("--base", type=Path, default=Path(".cache/v4-fashn-weights"))
    parser.add_argument("--source", type=Path, default=Path(".cache/fashn-src/src/fashn_vton"))
    parser.add_argument("--worker", default="http://127.0.0.1:8780/keyframe")
    parser.add_argument("--remote-timeout", type=float, default=8.)
    parser.add_argument("--closeups-only", action="store_true")
    run(parser.parse_args())
