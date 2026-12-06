"""Sharded semantic FASHN labels for licensed real-person pairs."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import URLError
from urllib.request import urlopen
import hashlib
import re

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from training.archive import append_record, read_lines, sha256, write_json
from training.archive_v30 import pack
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import GARMENT, REVISION, PoseReader
from training.teacher_clothing_qc import (
    FIELD, REASON, THRESHOLD, UNLABELLED_PRINT_FLOOR, excluded_pairs, retained_clothing,
    review_archived_pairs, unlabelled_print_ratio,
)
from training.teacher_v30 import psnr, qc_v30, restore_pose, save_masks
from training.fashn_v15 import FashnV15, NOISE_VERSION

QC_APPROVED_TRAIN_TARGET = 3500


def teacher_masks(person, teacher, points, source_parse, teacher_parse):
    rejected, metrics, masks = qc_v30(person, teacher, points)
    if masks is None:
        return rejected, metrics, None
    size = (person.shape[1], person.shape[0])

    def resampled(masks):
        return cv2.resize(masks.transpose(1, 2, 0), size, interpolation=cv2.INTER_LINEAR)

    original = resampled(source_parse)
    truth = resampled(teacher_parse)
    old_clothes = original[..., 4]
    face = (original[..., 1] + original[..., 3]) > .60
    target_clothes = truth[..., 4]
    changes = (cv2.absdiff(person, teacher).mean(axis=-1) / 255).astype(np.float32)
    # The six-class parser provides the strong cloth/skin separation. Use the
    # RGB targets on low-confidence boundaries, including the orange print.
    visible = (target_clothes > .43).astype(np.uint8)
    visible = (cv2.morphologyEx(visible, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0) & ~face
    masks["fabric"] = cv2.GaussianBlur(visible.astype(np.float32), (3, 3), .65)
    masks["fg"] *= truth[..., 2]
    masks["hull"] = np.maximum(masks["hull"] * (target_clothes + masks["fg"]).clip(0, 1), masks["fabric"])
    skin_before = original[..., 2]
    skin_after = truth[..., 2]
    masks["fg"] = np.maximum(masks["fg"], skin_before * skin_after * (1 - masks["fabric"]) * masks["hull"])
    masks["erase"] = cv2.GaussianBlur((changes > .065).astype(np.float32) * old_clothes
                                     * (1 - masks["fabric"]), (3, 3), .65)
    for key in masks:
        masks[key] = masks[key].astype(np.float32)
        masks[key][face] = 0
    # Compute outer background on pixels both parsers identify as scene; the
    # previous anatomical QC may include visible legs or a sleeve as background.
    semantic_scene = (original[..., 0] >= .90) & (truth[..., 0] >= .90)
    scene_db = psnr(person, teacher, semantic_scene)
    metrics["semantic_background_psnr"] = scene_db
    if scene_db is not None and scene_db < 22 and "outer_background" not in rejected:
        rejected.append("outer_background")
    metrics["teacher_parse_clothes_fraction"] = float(visible.mean())
    if metrics["teacher_parse_clothes_fraction"] < .05 and "missing_graphite_fabric" not in rejected:
        rejected.append("missing_graphite_fabric")
    retained = retained_clothing(person, teacher, points, old_clothes, masks)
    metrics[FIELD] = retained
    if retained is not None and retained >= THRESHOLD:
        rejected.append(REASON)
    metrics["logo_pixels"] = int(np.count_nonzero(masks["logo"]))
    if not rejected and not metrics["logo_pixels"]:
        unlabelled = unlabelled_print_ratio(person, teacher, points, truth)
        metrics["unlabelled_print_shoulder_area_ratio"] = unlabelled
        if unlabelled >= UNLABELLED_PRINT_FLOOR:
            rejected.append("visible_print_without_mask")
    return rejected, metrics, masks


def rehydrate(row):
    with urlopen(row["source_url"], timeout=30) as response:
        original = response.read(20 << 20)
    if hashlib.sha256(original).hexdigest() != row["original_sha256"]:
        raise ValueError(f"Pixel source changed after curation: {row['sample_id']}")
    with Image.open(BytesIO(original)) as raw:
        photo = ImageOps.exif_transpose(raw).convert("RGB").crop(row["crop_xyxy"])
    # Preserve only observed source pixels. A central crop avoids teaching
    # long, repeated edge patterns from candidate-discovery letterboxes.
    photo = ImageOps.fit(photo, (576, 864), method=Image.Resampling.LANCZOS, centering=(.5, .36))
    return np.array(photo, copy=True)


def fetch_candidate(row):
    for attempt in range(3):
        try:
            return rehydrate(row), None
        except (URLError, OSError) as error:
            reason = f"source_{type(error).__name__}"
            if attempt < 2:
                sleep(1 + attempt)
        except ValueError:
            return None, "source_content_mismatch"
    return None, reason


def teacher_candidates(archive):
    data = archive / "datasets"
    held = data / "v40_heldout_groups.json"
    held_groups = set(json.loads(held.read_text())["groups"]) if held.is_file() else set()
    train = [row for row in read_lines(data / "open_images_train.jsonl") if row["job_id"] not in held_groups]
    train_authors = {row["job_id"] for row in train}
    val = [r for r in read_lines(data / "open_images_validation.jsonl") if r["job_id"] not in train_authors | held_groups]
    merged = val + train
    depictions = re.compile(r"\b(statue|statuette|sculpture|figurine|mannequin|puppet|painted portrait|waxwork)\b", re.I)
    removed = [row["sample_id"] for row in merged if depictions.search(row["title"])]
    excluded = set(removed)
    return [row for row in merged if row["sample_id"] not in excluded], removed


def record_teacher_pair(archive, row, person, image, condition_pose, poses, parser, seed, steps):
    teacher = np.asarray(image)
    points = restore_pose(person, poses)
    source_parse = parser(person)
    target_parse = parser(teacher)
    rejected, metrics, masks = teacher_masks(person, teacher, points, source_parse, target_parse)
    directory = archive / "datasets/labeled_real_v31" / row["sample_id"]
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(person).save(directory / "person.png")
    image.save(directory / "teacher.png")
    Image.fromarray(condition_pose[..., 0]).save(directory / "fashn_pose.png")
    np.savez_compressed(directory / "parse6.npz", probability=np.uint8(np.rint(source_parse * 255)))
    if masks is not None:
        save_masks(directory, points, masks)
    return dict(row, pair=str(directory.relative_to(archive)), person_name="person.png", accepted=not rejected,
                qc_reasons=rejected, qc_metrics=metrics, teacher_revision=REVISION,
                original_candidate_sha256=row["input_sha256"], input_sha256=sha256(directory / "person.png"),
                teacher_sha256=sha256(directory / "teacher.png"), diffusion_steps=steps, seed=seed,
                noise_version=NOISE_VERSION, guidance=1.5, pose_condition_sha256=sha256(directory / "fashn_pose.png"),
                teacher_input_transform="2:3 in-bounds Lanczos crop; no repeated source edges")


def label(archive, weights, gpu, publisher, limit=None):
    data = archive / "datasets"
    merged, removed = teacher_candidates(archive)
    if removed:
        write_json(data / "v31_depiction_title_exclusions.json", {"excluded_ids": removed})
    output = data / "dataset_manifest_v31_real.jsonl"
    prior = read_lines(output)
    if review_archived_pairs(archive, prior):
        publisher.publish("Archive V4 review for retained original clothing")
    excluded = excluded_pairs(archive)
    existing = {row["sample_id"] for row in prior}
    accepted_train = {row["original_sha256"] for row in prior if row["split"] == "train" and row["accepted"]
                      and row["sample_id"] not in excluded}
    todo = [row for row in merged if row["sample_id"] not in existing]
    if limit:
        todo = todo[:limit]
    if not todo or len(accepted_train) >= QC_APPROVED_TRAIN_TARGET:
        return
    with Image.open(GARMENT) as image:
        cloth = Image.new("RGB", image.size, "white")
        cloth.paste(image, mask=image.getchannel("A"))
    model = FashnV15(weights, cloth, "cuda")
    if model.dtype != torch.bfloat16:
        raise RuntimeError(f"V4 requires FASHN BF16, got {model.dtype}")
    eager_velocity = model.velocity
    model.velocity = torch.compile(eager_velocity, dynamic=False)
    steps = 20
    write_json(archive / "training_logs/v31_teacher_schedule.json", {
        "selected": steps, "guidance": 1.5, "time_convention": "t=0 noise; t=1 clean",
        "portable_noise": NOISE_VERSION,
    })
    # Fixed batch size prevents repeated Dynamo compiles. The final batch is padded,
    # and those padded labels are never written to the dataset.
    default_batch = 12 if gpu == "H100" or torch.cuda.get_device_properties(0).total_memory >= 70 * 2**30 else 8
    poses, parser = PoseReader(), SemanticParser()
    batches, done, shard, batch_size = 0, len(existing), [], default_batch
    with ThreadPoolExecutor(max_workers=8) as download:
        while todo:
            started = perf_counter()
            attempted = todo[:batch_size]
            fetched = list(download.map(fetch_candidate, attempted))
            group, people, retrieval_failures = [], [], []
            for row, (image, failure) in zip(attempted, fetched, strict=True):
                if failure:
                    retrieval_failures.append({**row, "accepted": False, "qc_reasons": [failure],
                                               "stage": "source_rehydration"})
                else:
                    group.append(row)
                    people.append(image)
            if not group:
                for record in retrieval_failures:
                    append_record(output, record)
                done += len(attempted)
                todo = todo[len(attempted):]
                publisher.publish(f"Archive V3.1 source retrieval failures through {done}/{len(merged)}")
                continue
            padded = people + people[-1:] * (batch_size - len(people))
            seeds = [int(row["input_sha256"][:16], 16) % (2**63 - 1) for row in group]
            seeds += seeds[-1:] * (batch_size - len(seeds))
            try:
                predictions, condition_poses = model.generate(padded, seeds, steps, guidance=1.5)
                torch.cuda.synchronize()
            except torch._dynamo.exc.BackendCompilerFailed:
                if model.velocity is eager_velocity:
                    raise
                model.velocity = eager_velocity
                torch.cuda.empty_cache()
                continue
            except torch.OutOfMemoryError:
                if batch_size <= 1:
                    raise
                batch_size = max(1, batch_size // 2)
                torch.cuda.empty_cache()
                continue
            for record in retrieval_failures:
                append_record(output, record)
            for row_index, (row, person, image) in enumerate(zip(group, people, predictions[:len(group)], strict=True)):
                name = row["sample_id"]
                row = record_teacher_pair(archive, row, person, image, condition_poses[row_index], poses, parser,
                                          seeds[row_index], steps)
                if row["accepted"] and row["split"] == "train":
                    accepted_train.add(row["original_sha256"])
                shard.append((f"labeled_real_v31/{name}", row))
            done += len(attempted)
            batches += 1
            todo = todo[len(attempted):]
            duration = perf_counter() - started
            print(f"V3.1 FASHN step {done}/{len(merged)} · {duration:.1f}s · batch={batch_size}", flush=True)
            if len(shard) >= 48 or not todo or len(accepted_train) >= QC_APPROVED_TRAIN_TARGET:
                pack(archive, f"v31_real_labels_{done:05d}", [name for name, _ in shard])
                for _, row in shard:
                    append_record(output, row)
                shard.clear()
                publisher.publish(f"Archive V3.1 labels through {done}/{len(merged)}")
                if len(accepted_train) >= QC_APPROVED_TRAIN_TARGET:
                    break
        if shard:
            pack(archive, f"v31_real_labels_{done:05d}", [name for name, _ in shard])
            for _, row in shard:
                append_record(output, row)
    all_rows = read_lines(output)
    summary = {"submitted": len(all_rows), "accepted_train_real": len(accepted_train),
               "accepted_val_real": sum(r["accepted"] and r["split"] == "val" and r["sample_id"] not in excluded
                                        for r in all_rows),
               "target_accepted_train": QC_APPROVED_TRAIN_TARGET, "without_cg": True, "teacher_steps": steps}
    write_json(archive / "training_logs/v31_teacher_summary.json", summary)
    publisher.publish("Seal V3.1 real-person Teacher pair archive")
    return summary
