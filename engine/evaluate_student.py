"""Evaluate the trained student on the six blind inputs and an untouched 90-frame clip."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
from time import perf_counter

import cv2
import lpips
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
import torch

from engine.realtime_server import RealtimeEngine, StreamState, WEIGHTS
from training.archive import write_json
from training.coordinates import HEIGHT, WIDTH, crop_box, crop_landmarks
from training.teacher_factory import PoseReader

POSES = ("front", "side", "arm", "contrast", "turn40", "crossed")
ROOT = Path("artifacts_archive")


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


def static_run(root, engine, detect):
    directory = root/"evaluations/static_6pose_quads"
    blind = root/"datasets/blind_test_6"
    results = {}
    score = lpips.LPIPS(net="vgg").eval().requires_grad_(False)
    for pose in POSES:
        with Image.open(blind/f"{pose}.png") as source:
            frame = prepare(source,detect)
        output,alpha,model_ms,server_ms = render(frame,engine,StreamState())
        output.save(directory/f"student-{pose}.png")
        Image.fromarray((255*alpha).astype(np.uint8)).save(directory/f"alpha-{pose}.png")
        with Image.open(blind/f"fashn-{pose}.png") as teacher:
            metrics = compare(output,teacher.convert("RGB"),score)
        results[pose] = {"model_ms":model_ms,"server_ms":server_ms,"crop":frame.rectangle,**metrics}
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
    state = StreamState()
    logs, model_time, service_time = [], [], []
    prior_input = None
    for index, path in enumerate(frames):
        with Image.open(path) as image:
            frame = prepare(image,detect)
        smoothed,alpha,elapsed,wall = render(frame,engine,state)
        flat,_,_,_ = render(frame,engine,StreamState())
        fnum = f"{index:03d}"
        smoothed.save(animated/f"{fnum}.png")
        flat.save(independent/f"{fnum}.png")
        current_input = np.array(frame.full)
        current_smooth = np.array(smoothed)
        current_flat = np.array(flat)
        row = {"frame":index,"model_ms":elapsed,"server_ms":wall}
        if index >= 5:
            model_time.append(elapsed)
            service_time.append(wall)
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
               "browser_e2e_fps":None})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,default=ROOT)
    p.add_argument("--clip",type=Path)
    p.add_argument("--weights",type=Path,default=WEIGHTS)
    args = p.parse_args()
    engine,detect = RealtimeEngine(args.weights),PoseReader()
    static_run(args.archive,engine,detect)
    if args.clip:
        temporal_run(args.archive,args.clip,engine,detect)


if __name__ == "__main__":
    main()
