"""Incremental V2.0 FASHN labeling and seam supervision."""
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from training.archive import append_record, read_lines, sha256, write_json
from training.coordinates import WIDTH, HEIGHT, canonical_garment, crop_box, crop_landmarks
from training.flow_v20 import FLOW_KIND, register
from training.hardware import TEACHER_BATCH_SIZES
from training.pose_and_losses import pixel_centers, pose_geometry_torch, rasterize_pose_10ch_torch
from training.teacher_factory import GARMENT, REVISION, PoseReader, batch_teacher, qc


def masked_targets(person, teacher, points):
    h, w = person.shape[:2]
    pts = torch.from_numpy(points)[None]
    with torch.inference_mode():
        geom = pose_geometry_torch(pts, h, w)
        raster = rasterize_pose_10ch_torch(pts, h, w, geom)[0].numpy()
        _, hips, center, right, down, span, _ = geom
        x, y = pixel_centers(h, w, pts.device)
        x, y = x - center[0, 0], (y - center[0, 1]) * (h / w)
        along = (x * down[0, 0] + y * down[0, 1]) / span
        across = (x * right[0, 0] + y * right[0, 1]).abs() / span
        hip_extent = (((hips - center[:, None]) * pts.new_tensor((1, h / w))) * down[:, None]).sum(-1).mean()
        torso_limits = ((along >= -.24) & (along <= hip_extent / span + .32) & (across <= 1.13))
        anatomy = torso_limits[0, 0].numpy() | (raster[2:6].max(axis=0) > .25)
    keepout = raster[9] > .05
    delta = cv2.absdiff(person, teacher).mean(axis=-1)
    changed = ((delta > 18) & anatomy & ~keepout).astype(np.uint8)
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    tight = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, close)
    tight = cv2.dilate(tight, dilate)
    change = cv2.GaussianBlur(tight.astype(np.float32), (5, 5), 1.).clip(0, 1)
    change *= anatomy & ~keepout
    r, g, b = teacher.astype(np.float32).transpose(2, 0, 1) / 255
    charcoal = (np.maximum.reduce((r, g, b)) < .50) & ((np.maximum.reduce((r, g, b)) - np.minimum.reduce((r, g, b))) < .15)
    print_ink = (r > .38) & (r > 1.25 * g) & (g > 1.17 * b)
    torso = (raster[0] > .35) | (raster[2:4].max(axis=0) > .33)
    fabric = ((charcoal | print_ink) & torso & (change > .24) & ~keepout).astype(np.uint8)
    fabric = cv2.morphologyEx(fabric, cv2.MORPH_CLOSE, close) * (~keepout)
    return change, fabric


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def save_targets(folder, person, teacher, points):
    change, fabric = masked_targets(person, teacher, points)
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.rint(change * 255).astype(np.uint8)).save(folder / "change.png")
    Image.fromarray(fabric * np.uint8(255)).save(folder / "fabric.png")
    np.save(folder / "pose33.npy", points)
    return float((change > .5).mean()), float(fabric.mean())


def reuse_prior(root, archive, index):
    prior = {row["sample_id"]: row for row in read_lines(root / "datasets/dataset_manifest.jsonl") if row["accepted"]}
    if len(prior) != 310:
        raise ValueError(f"Expected 310 preserved Teacher pairs, received {len(prior)}")
    indexed = {row["sample_id"] for row in read_lines(index)}
    for sample, row in prior.items():
        if sample in indexed:
            continue
        old = root / "datasets/teacher_pairs" / sample
        destination = archive / "datasets/teacher_pairs" / sample
        points = np.load(old / "pose33.npy", allow_pickle=False)
        fraction, cloth = save_targets(destination, read_rgb(old / "person.png"), read_rgb(old / "teacher.png"), points)
        append_record(index, {**row, "truth_reused_from": "v11", "mask_version": "v20",
                              "v20_change_fraction": fraction, "v20_fabric_fraction": cloth})
    return len(prior)


def new_pair(archive, row, source, teacher_image, poses):
    original, label = np.array(source), np.array(teacher_image)
    before, after = poses(original), poses(label)
    stats, failures = qc(original, label, before, after)
    box = crop_box(before, *source.size) if before is not None else None
    if box is None:
        failures.append("service_crop_unavailable")
    elif min(before[0, 3], before[11, 3], before[12, 3]) < .32:
        failures.append("insufficient_visible_head_and_shoulders")
    held_out = row["split"] == "blind_video_test"
    folder = archive / "datasets/teacher_pairs" / row["sample_id"]
    if not failures and not held_out:
        x, y, w, h = box
        bounds = (x, y, x + w, y + h)
        person_crop = source.crop(bounds).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        teacher_crop = teacher_image.crop(bounds).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        points = crop_landmarks(before, box, *source.size)
        change, fabric = save_targets(folder, np.array(person_crop), np.array(teacher_crop), points)
        stats.update(change_fraction=change, fabric_fraction=fabric)
        if change < .025 or fabric < .012:
            failures.append("garment_change_too_small")
        else:
            person_crop.save(folder / "person.png")
            teacher_crop.save(folder / "teacher.png")
    if failures or held_out:
        unused = archive / "datasets/rejected_qc" / row["sample_id"]
        unused.mkdir(parents=True, exist_ok=True)
        teacher_image.save(unused / "teacher.png")
    return {**row, "pose_33": None if before is None else before.tolist(),
            "teacher_pose_33": None if after is None else after.tolist(),
            "qc_metrics": stats, "qc_reasons": failures, "crop_xywh": box,
            "status": "held_out" if held_out else ("rejected" if failures else "accepted"),
            "accepted": not failures and not held_out, "mask_version": "v20"}


def stage1(root, archive, weights, gpu, publisher, compile_model=True):
    flow = register(root)
    registry = archive / "datasets/flow_source_pool.jsonl"
    if read_lines(registry) != flow:
        raise ValueError("Committed Flow registry differs from verified source assets")
    index = archive / "datasets/dataset_manifest.jsonl"
    reused = reuse_prior(root, archive, index)
    publisher.publish("Archive V2.0 supervision for 310 reused Teacher pairs")
    seen = {row["sample_id"] for row in read_lines(index)}
    pending = [row for row in flow if row["sample_id"] not in seen]
    if pending:
        poses = PoseReader()
        with Image.open(GARMENT) as image:
            flat_lay = Image.new("RGB", image.size, "white")
            flat_lay.paste(image, mask=image.getchannel("A"))
        model = batch_teacher(weights, compile_model, flat_lay)
        frames = root / "datasets/flow_v12_assets/extracted_frames_576x864"
        batch_size = TEACHER_BATCH_SIZES[gpu]
        steps = 30
        progress = len(flow) - len(pending)
        while pending:
            batch = pending[:batch_size]
            images = [Image.fromarray(read_rgb(frames / row["file"])) for row in batch]
            seed = int(batch[0]["input_sha256"][:8], 16)
            started = perf_counter()
            try:
                labels = model.run_batch(images, steps, seed)
                torch.cuda.synchronize()
            except torch._dynamo.exc.BackendCompilerFailed:
                if not compile_model:
                    raise
                del model
                torch.cuda.empty_cache()
                model = batch_teacher(weights, False, flat_lay)
                compile_model = False
                continue
            except torch.OutOfMemoryError:
                if batch_size <= 1:
                    raise
                torch.cuda.empty_cache()
                batch_size = max(1, batch_size // 2)
                continue
            elapsed = perf_counter() - started
            for row, src, label in zip(batch, images, labels, strict=True):
                record = new_pair(archive, row, src, label, poses)
                record.update(teacher_revision=REVISION, seed=seed, diffusion_steps=steps,
                              teacher_batch_seconds=elapsed, teacher_batch_size=len(batch))
                append_record(index, record)
            progress += len(batch)
            pending = pending[len(batch):]
            append_record(archive / "training_logs/teacher_batches.jsonl", {
                "completed": progress, "total": len(flow), "batch_size": len(batch),
                "seconds": elapsed, "gpu": gpu, "steps": steps,
            })
            print(f"Teacher V2.0 step {progress}/{len(flow)} · {elapsed:.2f}s", flush=True)
            publisher.publish(f"Archive V2.0 Teacher batch through {progress}")
    rows = read_lines(index)
    accepted = Counter(row["split"] for row in rows if row["source_kind"] == FLOW_KIND and row["accepted"])
    if len(rows) != reused + len(flow):
        raise ValueError("V2.0 Teacher labeling did not preserve every row")
    write_json(archive / "training_logs/teacher_v20_summary.json", {
        "reused_v11": reused, "new_flow_labeled": len(flow), "accepted_flow_by_split": dict(accepted),
        "strict_blind_6_diffused": 0, "manifest_sha256": sha256(index),
    })
    publisher.publish("Seal incremental V2.0 Teacher dataset")
