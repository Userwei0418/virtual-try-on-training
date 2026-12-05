"""Batch FASHN VTON 1.5 labels into a resumable project archive."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from training.archive import SEED, append_record, read_lines, sha256, write_json
from training.coordinates import HEIGHT, WIDTH, canonical_garment, crop_box, crop_landmarks
from training.hardware import TEACHER_BATCH_SIZES, gpu_profile
from training.pose_and_losses import rasterize_pose_9ch
from training.source_pool import asset_path, validate_candidates

REVISION = "7c0f10af3f91ad4048fe9729c470a13ef905d25a"
MEDIA_POSE = Path("dist/assets/pose_landmarker_lite.task")
GARMENT = Path("dist/assets/field-tee-photo.png")
SIZE = (576, 864)
QC = {"face_psnr_db": 28., "landmark_drift": .10, "hand_psnr_db": 20.,
      "visibility": .42, "min_changed_fraction": .025}


class PoseReader:
    def __init__(self, path=MEDIA_POSE):
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=1,
            min_pose_detection_confidence=.55, min_pose_presence_confidence=.55,
        )
        self.model = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def __call__(self, image):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))
        result = self.model.detect(image).pose_landmarks
        if not result:
            return None
        return np.array([(p.x, p.y, p.z, p.visibility) for p in result[0]], dtype=np.float32)


def batch_teacher(weights, compile_model, flat_lay):
    from fashn_vton import TryOnPipeline
    from fashn_vton.dwpose import draw_pose
    from fashn_vton.utils import get_dummy_dw_keypoints, normalize_uint8_to_neg1_1, numpy_to_torch

    class FlatLayTeacher(TryOnPipeline):
        def _setup_hp_model(self):
            # Both masking functions return the input immediately in this fixed mode.
            self.hp_model = None

        def condition_tensor(self, items):
            # FASHN expects BCHW for both RGB inputs and grayscale pose maps.
            channels = [numpy_to_torch(a[..., None] if a.ndim == 2 else a) for a in items]
            return normalize_uint8_to_neg1_1(torch.stack(channels)).to(
                device=self.device, dtype=self.inference_dtype)

        @torch.inference_mode()
        def cache_garment(self, image):
            cloth = np.array(self.pre_resize(image, allow_upsampling=False))
            pose = draw_pose(get_dummy_dw_keypoints(), *cloth.shape[:2], grayscale=True)
            self.flat_garment = self.condition_tensor([self.resize_pad_fn(cloth)])
            self.flat_garment_pose = self.condition_tensor([
                self.resize_pad_fn(pose, interpolation=cv2.INTER_NEAREST_EXACT)
            ])

        @torch.inference_mode()
        def run_batch(self, images, steps, seed):
            if any(image.size != SIZE for image in images):
                raise ValueError("Batch inputs must share a fixed 2:3 canvas")
            torch.manual_seed(seed)
            arrays = [np.array(self.pre_resize(image, allow_upsampling=False)) for image in images]
            poses = []
            for image in arrays:
                keypoints = self.pose_model(image[..., ::-1])
                pose = draw_pose(keypoints, *image.shape[:2], grayscale=True)
                poses.append(self.resize_pad_fn(pose, interpolation=cv2.INTER_NEAREST_EXACT))
            garments = self.flat_garment.expand(len(images), -1, -1, -1)
            garment_poses = self.flat_garment_pose.expand(len(images), -1, -1, -1)
            person_poses = self.condition_tensor(poses)
            conditions = self.condition_tensor([self.resize_pad_fn(img, mem_padding=True) for img in arrays])
            output = self._sample(ca_images=conditions, garment_images=garments, person_poses=person_poses,
                                  garment_poses=garment_poses, num_timesteps=steps,
                                  garment_categories=torch.ones(len(images), dtype=torch.long, device=self.device),
                                  use_tqdm=False)
            return [self.resize_pad_fn.unpad(image).convert("RGB") for image in output]

    teacher = FlatLayTeacher(weights_dir=str(weights), device="cuda")
    teacher.cache_garment(flat_lay)
    if compile_model:
        teacher.tryon_model.forward_for_cfg = torch.compile(teacher.tryon_model.forward_for_cfg, mode="reduce-overhead")
    return teacher


def patch_psnr(left, right, center, radius):
    h, w = left.shape[:2]
    x, y = center[:2] * (w, h)
    x0, x1 = int(max(0, x-radius)), int(min(w, x+radius+1))
    y0, y1 = int(max(0, y-radius)), int(min(h, y+radius+1))
    if x0 >= x1 or y0 >= y1:
        return 0.
    delta = left[y0:y1, x0:x1].astype(np.float32) - right[y0:y1, x0:x1]
    return min(99., float(20 * np.log10(255 / max(.002, np.sqrt(np.mean(delta * delta))))))


def qc(person, tryon, before, after):
    if before is None or after is None:
        return {}, ["person_pose_missing" if before is None else "teacher_pose_missing"]
    errors = []
    span = max(float(np.linalg.norm((before[11, :2] - before[12, :2]) * (1, 1.5))), .07)
    anchor = np.array([0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 19, 20])
    visible = before[anchor, 3] > QC["visibility"]
    visible_ids = anchor[visible]
    if visible.sum() < 6:
        errors.append("insufficient_source_pose")
    shift = np.linalg.norm((before[visible_ids, :2] - after[visible_ids, :2]) * (1, 1.5), axis=1)
    drift = float(shift.max() / span) if len(shift) else None
    if drift is not None and drift > QC["landmark_drift"]:
        errors.append("visible_landmark_drift")
    if (after[visible_ids, 3] < .25).any():
        errors.append("lost_visible_landmark")
    face_psnr = patch_psnr(person, tryon, before[0], max(8, round(span * person.shape[1] * .21)))
    if face_psnr < QC["face_psnr_db"]:
        errors.append("face_patch_drift")
    hand_psnr = {}
    for wrist, index in ((15,19), (16,20)):
        if min(before[wrist, 3], before[index, 3]) > .65:
            center = (before[wrist] + before[index]) / 2
            hand_psnr[str(wrist)] = patch_psnr(person, tryon, center, max(5, round(span * person.shape[1] * .08)))
    if hand_psnr and min(hand_psnr.values()) < QC["hand_psnr_db"]:
        errors.append("hand_patch_drift")
    return {"landmark_drift": drift, "face_psnr_db": face_psnr, "hand_psnr_db": hand_psnr,
            "visible_landmarks": visible_ids.tolist()}, errors


@lru_cache(maxsize=1)
def dilation_kernel():
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def change_mask(person, teacher, pose):
    delta = np.mean(cv2.absdiff(person, teacher).astype(np.float32), axis=-1)
    changed = (delta > 22).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    h, w = changed.shape
    shoulder = pose[[11, 12], :2]
    hips = pose[[23, 24], :2]
    span = max(.1, np.linalg.norm(shoulder[0] - shoulder[1]))
    lo_x = int(np.clip(min(shoulder[:,0]) - .68*span,0,1)*w)
    hi_x = int(np.clip(max(shoulder[:,0]) + .68*span,0,1)*w)
    top = int(np.clip(min(shoulder[:,1]) - .18*span,0,1)*h)
    bottom = int(np.clip(max(hips[:,1]) + .2*span,0,1)*h)
    bounded = np.zeros_like(changed)
    bounded[top:bottom, lo_x:hi_x] = changed[top:bottom, lo_x:hi_x]
    bounded = cv2.dilate(bounded, dilation_kernel())
    face_x, face_y = np.round(pose[0, :2] * (w, h)).astype(int)
    cv2.ellipse(bounded, (face_x, face_y), (max(6,int(span*w*.2)),max(8,int(span*w*.22))),
                0, 0, 360, 0, -1)
    return cv2.GaussianBlur(bounded.astype(np.float32), (9,9), 1.7).clip(0,1)


def garment_mask(person, teacher, mask, pose):
    h, w = mask.shape
    region = rasterize_pose_9ch(pose, h, w)
    difference = np.mean(cv2.absdiff(person, teacher), axis=-1)
    # Prefer the changed torso and sleeve pixels that remain distinct from foreground arms.
    foreground = region[8] > .33
    body = (region[0] > .35) | (np.maximum(region[2], region[3]) > .48)
    return np.array((mask > .4) & (difference > 16) & body & ~foreground, dtype=np.uint8)


def save_pair(directory, person, output, mask, fabric, points, cloth, box):
    directory.mkdir(parents=True, exist_ok=True)
    x, y, w, h = box
    bounds = x, y, x + w, y + h
    person.crop(bounds).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).save(directory / "person.png")
    output.crop(bounds).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).save(directory / "teacher.png")
    cloth.save(directory / "garment.png")
    Image.fromarray(np.uint8(mask * 255)).crop(bounds).resize((WIDTH, HEIGHT)).save(directory / "change.png")
    Image.fromarray(fabric * np.uint8(255)).crop(bounds).resize((WIDTH, HEIGHT)).save(directory / "fabric.png")
    points = crop_landmarks(points, box, *person.size)
    np.save(directory / "pose33.npy", points)
    raster = rasterize_pose_9ch(points, HEIGHT, WIDTH).astype(np.float16)
    np.savez_compressed(directory / "pose9.npz", pose=raster)


def valid_archive(archive):
    archive.mkdir(exist_ok=True, parents=True)
    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name() if cuda else "CPU"
    return gpu_profile(gpu, cuda and torch.cuda.is_bf16_supported(including_emulation=False))


def stage1(args, on_batch=None):
    gpu_kind = valid_archive(args.archive)
    target = args.archive / "datasets"
    output = target / "teacher_pairs"
    output.mkdir(parents=True, exist_ok=True)
    index = target / "dataset_manifest.jsonl"
    rejected = target / "rejected_qc"
    rejected.mkdir(exist_ok=True)
    blind_folder = target / "blind_test_6"
    records = validate_candidates(args.source, blind_folder)
    blind_list = read_lines(blind_folder / "blind_sources.jsonl")
    indexed = read_lines(index)
    seen = {row["sample_id"]: row for row in indexed if row.get("teacher_revision")}
    candidates = [(asset_path(args.source, row["file"]), row) for row in records]
    candidates.extend((asset_path(blind_folder, row["file"]), row) for row in blind_list)
    selected = []
    for path, row in candidates:
        digest = sha256(path)
        previous = seen.get(row["sample_id"])
        if previous and previous["input_sha256"] != digest:
            raise RuntimeError(f"Source changed under a previously labeled sample ID: {path.name}")
        if row["split"] == "blind_test" and (target / "blind_test_6" / f"fashn-{row['sample_id']}.png").exists():
            if previous is None:
                append_record(index, {**row, "input_sha256": digest, "teacher_revision": REVISION,
                                      "status": "prior_teacher_reference", "accepted": False})
            continue
        if previous is None:
            selected.append((path, {**row, "input_sha256": digest}))
    if not selected:
        return
    people = PoseReader()
    with Image.open(GARMENT) as photo:
        cloth = canonical_garment(photo)
        flat_lay = Image.new("RGB", photo.size, "white")
        flat_lay.paste(photo, mask=photo.getchannel("A"))
    teacher = batch_teacher(args.weights, args.compile, flat_lay)
    speed_log = args.archive / "training_logs/teacher_batches.jsonl"
    schedule_file = args.archive / "training_logs/teacher_schedule.json"
    if gpu_kind == "L4":
        steps = 20
        write_json(schedule_file, {"chosen_steps": steps, "gpu": gpu_kind, "basis": "v1.1 L4 profile"})
    elif schedule_file.is_file():
        steps = json.loads(schedule_file.read_text())["chosen_steps"]
    else:
        import lpips
        metric = lpips.LPIPS(net="vgg").eval().to("cuda")
        probes = [Image.open(path).convert("RGB").resize(SIZE) for path, _ in selected[:3]]
        full = teacher.run_batch(probes, 30, SEED)
        fast = teacher.run_batch(probes, 20, SEED)

        def image_tensor(image):
            value = torch.from_numpy(np.array(image)).permute(2,0,1).float().to("cuda")
            return value[None] / 127.5 - 1

        with torch.inference_mode():
            score = [float(metric(image_tensor(a),image_tensor(b))) for a,b in zip(full,fast,strict=True)]
        steps = 20 if max(score) < .02 else 30
        write_json(schedule_file, {"chosen_steps": steps, "lpips_20_vs_30": score,
                                   "threshold": .02, "probe_samples": [row["sample_id"] for _, row in selected[:3]]})
        del metric
        torch.cuda.empty_cache()

    batch_size = args.batch_size or TEACHER_BATCH_SIZES[gpu_kind]
    offset = 0
    completed = len(candidates) - len(selected)
    while offset < len(selected):
        batch = selected[offset:offset + batch_size]
        images = [Image.open(path).convert("RGB").resize(SIZE, Image.Resampling.LANCZOS) for path,_ in batch]
        seed = int(batch[0][1]["input_sha256"][:8], 16)
        start = perf_counter()
        try:
            generated = teacher.run_batch(images, steps, seed)
            torch.cuda.synchronize()
        except torch.OutOfMemoryError:
            if batch_size <= 1:
                raise
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            continue
        inference_seconds = perf_counter() - start
        for (path, row), person, label in zip(batch, images, generated, strict=True):
            sample = row["sample_id"]
            before, after = people(np.array(person)), people(np.array(label))
            stats, errors = qc(np.array(person), np.array(label), before, after)
            box = None
            if before is not None:
                box = crop_box(before, *person.size)
                if box is None:
                    errors.append("service_crop_unavailable")
                mask = change_mask(np.array(person), np.array(label), before)
                stats["change_fraction"] = float((mask > .5).mean())
                if stats["change_fraction"] < QC["min_changed_fraction"]:
                    errors.append("garment_change_too_small")
            blind = row["split"] == "blind_test"
            row.update(pose_33=None if before is None else before.tolist(),
                       teacher_pose_33=None if after is None else after.tolist(),
                       qc_metrics=stats, qc_reasons=errors, crop_xywh=box, seed=seed, diffusion_steps=steps,
                       teacher_revision=REVISION, accepted=not errors and not blind,
                       teacher_batch_seconds=inference_seconds, teacher_batch_size=len(batch))
            if blind:
                legacy = target / "blind_test_6" / f"fashn-{sample}.png"
                if not legacy.exists():
                    label.save(legacy)
            elif errors:
                error_dir = rejected / sample
                error_dir.mkdir(exist_ok=True)
                shutil.copy2(path, error_dir / path.name)
                label.save(error_dir / "teacher.png")
                append_record(rejected / "reasons.jsonl", row)
            else:
                label_array, source_array = np.array(label), np.array(person)
                fabric = garment_mask(source_array, label_array, mask, before)
                save_pair(output/sample, person, label, mask, fabric, before, cloth, box)
            append_record(index, row)
        offset += len(batch)
        append_record(speed_log, {"completed": offset, "remaining": len(selected) - offset,
                                   "seconds": perf_counter() - start, "steps": steps, "batch_size": len(batch),
                                   "gpu": torch.cuda.get_device_name()})
        print(f"Teacher step {completed + offset}/{len(candidates)} "
              f"batch_size={len(batch)} batch_seconds={perf_counter() - start:.2f}", flush=True)
        if on_batch:
            on_batch()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--compile", action="store_true")
    stage1(p.parse_args())


if __name__ == "__main__":
    main()
