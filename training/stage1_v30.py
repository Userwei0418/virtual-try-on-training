"""Prepare project-generated bulky tops and label each new source exactly once."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from training.archive import append_record, read_lines, sha256, write_json
from training.archive_v30 import pack
from training.teacher_factory import GARMENT, REVISION, SIZE, PoseReader, batch_teacher
from training.teacher_v30 import photograph, qc_v30, restore_pose, save_masks


def stage_sources(archive, sheets):
    source_root = archive / "datasets/topup_sources"
    registry = archive / "datasets/topup_registry.jsonl"
    expected = source_root / "contact_sheets"
    expected.mkdir(parents=True, exist_ok=True)
    for sheet in sheets:
        number, filename, prompt = sheet
        source = Path(filename)
        original = expected / f"sheet-{number}.png"
        original.write_bytes(source.read_bytes())
        group_sha = sha256(original)
        with Image.open(original) as image:
            image = image.convert("RGB")
            w, h = image.size
            for row in range(3):
                for col in range(3):
                    box = (round(w * col / 3), round(h * row / 3),
                           round(w * (col + 1) / 3), round(h * (row + 1) / 3))
                    job = f"v30-bulky-{number}-subject-{row + 1}"
                    sample = f"{job}-p{col + 1}"
                    destination = source_root / f"{sample}.jpg"
                    image.crop(box).resize((768, 432), Image.Resampling.LANCZOS).save(
                        destination, quality=96, subsampling=0)
                    record = dict(sample_id=sample, identity=job, job_id=job, frame_index=col,
                                  source_kind="imagegen_photo", source="Built-in ImageGen",
                                  license="Project synthetic imagery", prompt=prompt, source_sha256=group_sha,
                                  input_sha256=sha256(destination), split="blind_video_test" if number == "08"
                                  else ("val" if number == "07" else "train"),
                                  source_path=str(destination.relative_to(archive)), source_box=box,
                                  bulky_source=True, intended_view=["front", "turn_or_arm", "chin_only"][col])
                    if number == "08":
                        record["split"] = "bulky_blind"
                    append_record(registry, record)


def portrait_canvas(image):
    w, h = image.size
    canvas_w, canvas_h = SIZE
    scale = min(canvas_w / w, canvas_h / h)
    resized = image.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    iw, ih = resized.size
    # Preserve landscape field of view while providing the Teacher model its native canvas.
    left, top = (canvas_w - iw) // 2, (canvas_h - ih) // 2
    arr = cv2.copyMakeBorder(np.asarray(resized), top, canvas_h - ih - top, left, canvas_w - iw - left,
                             cv2.BORDER_REPLICATE)
    return Image.fromarray(arr), (left, top, left + iw, top + ih)


def stage1(archive, weights, gpu, publish):
    rows = read_lines(archive / "datasets/topup_registry.jsonl")
    index = archive / "datasets/dataset_manifest.jsonl"
    existing = {row["sample_id"] for row in read_lines(index)}
    pending = [row for row in rows if row["sample_id"] not in existing]
    if not pending:
        return
    poses = PoseReader()
    with Image.open(GARMENT) as image:
        flat_lay = Image.new("RGB", image.size, "white")
        flat_lay.paste(image, mask=image.getchannel("A"))
    model = batch_teacher(weights, False, flat_lay)
    if model.inference_dtype != torch.bfloat16:
        raise RuntimeError(f"Teacher precision must be BF16, got {model.inference_dtype}")
    batch_size, steps = (8 if gpu == "H100" else 5), 24
    count = len(rows) - len(pending)
    while pending:
        candidates = pending[:batch_size]
        started = perf_counter()
        loaded = [Image.open(archive / r["source_path"]).convert("RGB") for r in candidates]
        inputs, crops = zip(*(portrait_canvas(source) for source in loaded), strict=True)
        seed = int(candidates[0]["input_sha256"][:8], 16)
        try:
            result = model.run_batch(inputs, steps, seed)
            torch.cuda.synchronize()
        except torch.OutOfMemoryError:
            if batch_size <= 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
            continue
        shard, records = [], []
        for row, src, labelled, crop in zip(candidates, loaded, result, crops, strict=True):
            sample = row["sample_id"]
            target = labelled.crop(crop).resize(src.size, Image.Resampling.LANCZOS)
            points = restore_pose(np.asarray(src), poses)
            reasons, qc_stats, masks = qc_v30(np.asarray(src), np.asarray(target), points)
            directory = archive / "datasets/topup_pairs" / sample
            directory.mkdir(parents=True, exist_ok=True)
            source_path = archive / row["source_path"]
            (directory / "person.jpg").write_bytes(source_path.read_bytes())
            target.save(directory / "teacher.png")
            if masks is not None:
                save_masks(directory, points, masks)
            shard.append(f"topup_pairs/{sample}")
            records.append({**row, "accepted": not reasons and row["split"] != "bulky_blind",
                            "pair": str(directory.relative_to(archive)), "person_name": "person.jpg",
                            "teacher_sha256": sha256(directory / "teacher.png"), "qc_reasons": reasons,
                            "qc_metrics": qc_stats, "teacher_revision": REVISION, "diffusion_steps": steps,
                            "seed": seed, "v30_pose": points.tolist() if points is not None else None})
        count += len(candidates)
        pack(archive, f"topup_labels_{count:03d}", shard)
        for record in records:
            append_record(index, record)
        elapsed = perf_counter() - started
        append_record(archive / "training_logs/stage1_teacher_batches.jsonl",
                      {"step": count, "total": len(rows), "seconds": elapsed, "batch": len(candidates)})
        print(f"Stage 1 step {count}/{len(rows)} · {elapsed:.2f}s", flush=True)
        publish(f"Archive V3.0 Teacher labels through {count}/{len(rows)}")
        pending = pending[len(candidates):]
    all_rows = read_lines(index)
    report = dict(total_train_val=sum(r["accepted"] for r in all_rows),
                  bulk_train_pairs=sum(r["accepted"] and r["split"] == "train" and r["bulky_source"] for r in all_rows),
                  accepted_topup_by_split=dict(Counter(r["split"] for r in all_rows
                                                     if r["accepted"] and r["sample_id"].startswith("v30-bulky"))),
                  rejected_topup=sum(r["qc_reasons"] != [] for r in all_rows if r["sample_id"].startswith("v30-bulky")),
                  blind_topup=sum(r["split"] == "bulky_blind" for r in all_rows),
                  historical_flow_rediffused=0)
    write_json(archive / "training_logs/stage1_summary.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sheet_paths", type=Path)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v30"))
    args = p.parse_args()
    stage_sources(args.archive, json.loads(args.sheet_paths.read_text()))
