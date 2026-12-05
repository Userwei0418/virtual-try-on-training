"""Evaluate the trained student on the six blind inputs and an untouched 90-frame clip."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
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
from skimage.metrics import structural_similarity
import torch

from engine.realtime_server import RealtimeEngine, StreamState, WEIGHTS
from training.archive import read_lines, write_json
from training.coordinates import HEIGHT, WIDTH, crop_box, crop_landmarks
from training.teacher_factory import PoseReader

POSES = ("front", "side", "arm", "contrast", "turn40", "crossed")
ROOT = Path("artifacts_archive/v20")


def reference_archive(archive):
    return archive.parent if archive.name == "v20" else archive


@dataclass
class Frame:
    full: Image.Image
    crop: np.ndarray
    rectangle: tuple[int, int, int, int]
    pose: np.ndarray


def prepare(image, detect):
    full = image.convert("RGB")
    pts = detect(np.array(full))
    if pts is None:
        raise ValueError("Pose missing")
    box = crop_box(pts, *full.size)
    if box is None:
        raise ValueError("Upper-body crop missing")
    x,y,w,h = box
    region = full.crop((x,y,x+w,y+h)).resize((WIDTH,HEIGHT),Image.Resampling.BILINEAR).convert("RGBA")
    return Frame(full, np.array(region), box, crop_landmarks(pts,box,*full.size))


def render(frame, engine, state):
    rgba, model_ms, server_ms = engine.infer(frame.crop,frame.pose,state)
    x,y,w,h = frame.rectangle
    patch = Image.frombytes("RGBA", (WIDTH,HEIGHT), rgba).resize((w,h),Image.Resampling.BILINEAR)
    merged = frame.full.copy()
    merged.paste(patch,(x,y),patch)
    alpha = np.zeros((merged.height,merged.width),dtype=np.float32)
    alpha[y:y+h,x:x+w] = np.array(patch.getchannel("A"),dtype=np.float32) / 255
    return merged,alpha,model_ms,server_ms


def compare(output, teacher, score):
    a, b = np.array(output,dtype=np.float32)/255,np.array(teacher,dtype=np.float32)/255
    error = np.square(a-b).mean()
    with torch.inference_mode():
        pair = [torch.from_numpy(x).permute(2,0,1)[None]*2-1 for x in (a,b)]
        perceptual = float(score(*pair).item())
    return {"psnr": float(-10*np.log10(max(1e-10,error))),
            "ssim": float(structural_similarity(a,b,data_range=1.,channel_axis=-1)),
            "lpips": perceptual}


@torch.inference_mode()
def static_layers(frame, engine, path):
    person = engine.tensor(np.ascontiguousarray(frame.crop[:, :, :3]))
    out = engine.predict(person, frame.pose, StreamState())
    flow = torch.cat((out["flow"] * .4 + .5, torch.full_like(out["alpha_roi"], .45)), dim=1)
    warp = torch.cat((out["warped_rgb"], out["warped_alpha"]), dim=1)
    panels = (
        ("Flow", flow), ("Warped garment", warp), ("Shading", out["shading"] / 1.5),
        ("Visibility", out["vis_mask"]), ("Alpha ROI", out["alpha_roi"]),
    )
    if "head_keepout" in out:
        panels += (("Head keepout", out["head_keepout"]),)
    strip = Image.new("RGB", (len(panels) * 198, 315), "#212621")
    labels = ImageDraw.Draw(strip)
    for index, (name, layer) in enumerate(panels):
        pixels = layer[0].clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        tile = Image.fromarray(pixels.squeeze(-1) if pixels.shape[-1] == 1 else pixels)
        tile = tile.resize((192, 288), Image.Resampling.BILINEAR)
        left = index * 198 + 3
        labels.text((left, 4), name, fill="white")
        strip.paste(tile, (left, 21), tile if tile.mode == "RGBA" else None)
    strip.save(path, quality=93)
    if "head_keepout" not in out:
        return {}
    head = out["head_keepout"] >= .999
    face_area = int(head.sum().item())
    face_max_alpha = float((out["alpha_roi"] * head).amax().item())
    return {"protected_head_pixels": face_area, "face_core_max_alpha": face_max_alpha}


def static_run(root, engine, detect):
    directory = root/"evaluations/static_6pose_quads"
    directory.mkdir(parents=True, exist_ok=True)
    blind = reference_archive(root)/"datasets/blind_test_6"
    results = {}
    score = lpips.LPIPS(net="vgg").eval().requires_grad_(False)
    for pose in POSES:
        with Image.open(blind/f"{pose}.png") as source:
            frame = prepare(source,detect)
        output,alpha,model_ms,server_ms = render(frame,engine,StreamState())
        output.save(directory/f"student-{pose}.png")
        Image.fromarray((255*alpha).astype(np.uint8)).save(directory/f"alpha-{pose}.png")
        protection = static_layers(frame, engine, directory/f"layers-{pose}.jpg")
        with Image.open(blind/f"fashn-{pose}.png") as teacher:
            metrics = compare(output,teacher.convert("RGB"),score)
        results[pose] = {"model_ms":model_ms,"server_ms":server_ms,"crop":frame.rectangle,**protection,**metrics}
    write_json(directory/"metrics.json",results)


def optical_error(previous, current, previous_input, current_input, mask):
    old_luma = cv2.cvtColor(previous_input,cv2.COLOR_RGB2GRAY)
    new_luma = cv2.cvtColor(current_input,cv2.COLOR_RGB2GRAY)
    backward = cv2.calcOpticalFlowFarneback(new_luma,old_luma,None,.5,3,15,3,5,1.2,0)
    yy,xx = np.mgrid[:current.shape[0],:current.shape[1]].astype(np.float32)
    warped = cv2.remap(previous,xx+backward[:,:,0],yy+backward[:,:,1],cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    return float(np.abs(warped.astype(np.float32)-current).mean(axis=-1)[mask].mean()/255) if mask.any() else None


def temporal_run(root, source, engine, detect):
    frames = sorted(source.glob("*.jpg"))
    if len(frames) != 90:
        raise ValueError(f"Temporal sequence requires exactly 90 frames; found {len(frames)}")
    target = root/"evaluations/temporal_90f_clip"
    animated = target/"ema_frames"
    independent = target/"unfiltered_frames"
    for directory in (animated,independent):
        directory.mkdir(parents=True,exist_ok=True)
    prepared = []
    for path in frames:
        with Image.open(path) as image:
            prepared.append(prepare(image, detect))
    # Predecoded real pose/image pairs let the MPS timing measure warmed inference
    # without interleaving video encoding, optical flow, or MediaPipe CPU work.
    timing_state = StreamState()
    model_time, service_time = [], []
    for frame in prepared[:5]:
        engine.infer(frame.crop, frame.pose, timing_state)
    for frame in prepared:
        _, elapsed, wall = engine.infer(frame.crop, frame.pose, timing_state)
        model_time.append(elapsed)
        service_time.append(wall)

    state = StreamState()
    logs = []
    prior_input = None
    for index, frame in enumerate(prepared):
        smoothed,alpha,elapsed,wall = render(frame,engine,state)
        flat,_,_,_ = render(frame,engine,StreamState())
        fnum = f"{index:03d}"
        smoothed.save(animated/f"{fnum}.png")
        flat.save(independent/f"{fnum}.png")
        current_input = np.array(frame.full)
        current_smooth = np.array(smoothed)
        current_flat = np.array(flat)
        row = {"frame":index,"model_ms":elapsed,"server_ms":wall}
        if prior_input is not None:
            row["ema_warp_error"] = optical_error(prior_smooth,current_smooth,prior_input,current_input,alpha>.2)
            row["independent_warp_error"] = optical_error(prior_flat,current_flat,prior_input,current_input,alpha>.2)
        logs.append(row)
        prior_input,prior_smooth,prior_flat = current_input,current_smooth,current_flat
    for directory in (animated,independent):
        subprocess.run(["ffmpeg","-y","-loglevel","error","-framerate","30","-i",str(directory/"%03d.png"),
                        "-c:v","libx264","-pix_fmt","yuv420p",str(target/f"{directory.name}.mp4")], check=True)
    shared = [row for row in logs if row.get("ema_warp_error") is not None and
              row.get("independent_warp_error") is not None]
    ema_mean = float(np.mean([row["ema_warp_error"] for row in shared])) if shared else None
    independent_mean = float(np.mean([row["independent_warp_error"] for row in shared])) if shared else None
    write_json(target/"warp_error.json",{"frames":logs,"ema_mean":ema_mean,"independent_mean":independent_mean,
               "independent_over_ema":independent_mean/max(ema_mean,1e-9) if ema_mean is not None else None})
    write_json(root/"evaluations/m5_latency_profile.json",{"device":"Apple M5 MPS","dtype":"float16","n":len(model_time),
               "model_p50_ms":float(np.percentile(model_time,50)),"model_p95_ms":float(np.percentile(model_time,95)),
               "server_p50_ms":float(np.percentile(service_time,50)),"server_p95_ms":float(np.percentile(service_time,95)),
               "warmup_frames": 5, "input": "90 decoded pose/image pairs",
               "conditioning": engine.condition_mode, "browser_e2e_fps":None})


def publish_comparison(archive, destination):
    baseline_folder = destination.parent / "neural-inputs"
    baseline = json.loads((destination.parent / "neural-metrics.json").read_text())
    references = reference_archive(archive)
    blind = references / "datasets/blind_test_6"
    version = "V2.0" if archive.name == "v20" else "V1.1"
    evaluation = archive / "evaluations/static_6pose_quads"
    student = json.loads((evaluation / "metrics.json").read_text())
    validation = json.loads((archive / "training_logs/best_validation.json").read_text())
    teacher_rows = {row["sample_id"]: row for row in read_lines(references / "datasets/dataset_manifest.jsonl")
                    if row["split"] == "blind_test"}
    display = ("正面", "侧身", "抬手横胸", "亮色领袖", "约 40° 侧身", "双臂交叉")
    destination.mkdir(exist_ok=True, parents=True)
    statistics = {}
    sections = []
    for pose, title in zip(POSES, display, strict=True):
        teacher = baseline["teacher"].get(pose, {}).copy()
        row = teacher_rows.get(pose, {})
        if "teacher_batch_seconds" in row:
            teacher.update(batch_seconds=row["teacher_batch_seconds"], batch_size=row["teacher_batch_size"])
            teacher_caption = f"{teacher['batch_seconds']:.2f} s / {teacher['batch_size']} 张"
        else:
            teacher_caption = f"{teacher['seconds']:.2f} s / 张"
        stats = statistics[pose] = {"mesh": baseline["baseline"][pose], "student": student[pose], "teacher": teacher}
        panels = (
            (blind / f"{pose}.png", "原图"),
            (baseline_folder / f"mirror-{pose}.png", f"2D 网格 · {stats['mesh']['ms']:.1f} ms"),
            (evaluation / f"student-{pose}.png", f"PF-WarpTryOn-Lite {version} · {student[pose]['model_ms']:.1f} ms"),
            (blind / f"fashn-{pose}.png", f"FASHN Teacher · {teacher_caption}"),
        )
        figures = []
        for file, caption in panels:
            copyfile(file, destination / file.name)
            figures.append(f'<figure><figcaption>{escape(caption)}</figcaption>'
                           f'<a href="{file.name}"><img src="{file.name}" alt="{escape(caption)}"></a></figure>')
        sections.append(f'<section><h2>{title}</h2><div>{"".join(figures)}</div></section>')
    latency = json.loads((archive / "evaluations/m5_latency_profile.json").read_text())
    temporal = json.loads((archive / "evaluations/temporal_90f_clip/warp_error.json").read_text())
    write_json(destination / "metrics.json", {"poses": statistics, "teacher_validation": validation,
               "m5_latency": latency, "temporal": temporal})
    fps = latency.get("browser_e2e_fps")
    browser_summary = f"Chrome 720p 视频回放 {fps:.1f} FPS" if fps is not None else "Chrome 端到端帧率待测"
    temporal_ratio = temporal.get("independent_over_ema")
    temporal_summary = f"未平滑与 EMA 的光流对齐误差比 {temporal_ratio:.2f} 倍" if temporal_ratio is not None else "光流对齐误差比待测"
    cards = "\n".join(sections)
    (destination / "index.html").write_text(f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>神经试衣 {version} 盲测</title>
<style>
body {{ margin: 2rem auto; padding: 1rem; max-width: 76rem; background: #161c19;
        color: #edf2ee; font: 16px/1.5 system-ui, sans-serif }}
a {{ color: #c5eead }} h1, h2 {{ margin: 1rem 0 .5rem }}
section div {{ display: grid; grid-template-columns: repeat(4,minmax(0,1fr)); gap: .75rem }}
figure {{ margin: 0 }} figcaption {{ margin-bottom: .4rem; font-size: .86rem }}
img {{ width: 100%; display: block; aspect-ratio: 2 / 3; object-fit: contain; background: #222926 }}
@media (max-width: 680px) {{ section div {{ grid-template-columns: repeat(2,minmax(0,1fr)) }} }}
</style>
<main><h1>神经试衣 {version} 盲测</h1>
<p>留出验证集 PSNR {validation['psnr']:.2f} dB · SSIM {validation['ssim']:.3f}
 · LPIPS {validation['lpips']:.3f}。<a href="metrics.json">指标 JSON</a></p>
<p>Apple M5 FP16 模型 p50 {latency['model_p50_ms']:.1f} ms，p95 {latency['model_p95_ms']:.1f} ms。
{browser_summary}。{len(temporal['frames'])} 帧运动测试中，{temporal_summary}。</p>
{cards}</main></html>
""", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,default=ROOT)
    p.add_argument("--clip",type=Path)
    p.add_argument("--weights",type=Path,default=WEIGHTS)
    p.add_argument("--publish-dir",type=Path)
    args = p.parse_args()
    engine,detect = RealtimeEngine(args.weights),PoseReader()
    static_run(args.archive,engine,detect)
    if args.clip:
        temporal_run(args.archive,args.clip,engine,detect)
    if args.publish_dir:
        publish_comparison(args.archive,args.publish_dir)


if __name__ == "__main__":
    main()
