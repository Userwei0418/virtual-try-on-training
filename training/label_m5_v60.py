"""Render the curated Native Hybrid pool and validate visual approvals locally."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter, time

import cv2
import numpy as np
from PIL import Image
import torch

from engine.fashn_mlx import MlxFashn, local_pose_detector
from engine.livemirror_engine import in_frame_landmarks, sized_maps
from training.archive import read_lines, sha256, write_json
from training.evaluate_agnostic_v52 import crop_points
from training.evaluate_hybrid_v60 import model_image, panel
from training.evaluate_teacher_v60_reference import composite_for_reference, open_image, paste_raw
from training.fashn_v15 import BASE_SHA256, FAST, NATIVE, pack_noise, upstream
from training.garment_shape_v60 import garment_shape, structured_old_clothes
from training.hybrid_teacher_v60 import HybridConditioner
from training.prepare_webcam_v50 import source_crops
from training.real_sources_v31 import SemanticParser
from training.resume_v60_inputs import write_jsonl
from training.teacher_v60 import black_pad_spill, print_mask, seam_rgb


VISUAL_FIELDS = ("neckline", "sleeves", "silhouette", "garment_detail", "old_clothing_erased", "identity_and_scene")
CANVAS_FIELDS = ("scene", "pose", "garment", "garment_pose", "padding_ltrb")
MIN_TRAIN_PAIRS = 36
TARGET_TRAIN_PAIRS = 40
# These measurements can respond to unchanged underlayers or natural edges.
# Only a hash-bound visual decision can clear them.
REVIEWABLE = {"disocclusion_seam", "severe_structured_old_clothes", "composited_background_psnr"}


class EulerTargets:
    """Sample the piecewise-linear native Teacher trajectory on the Student grid."""
    def __init__(self, teacher, student):
        self.teacher = teacher
        self.student = student
        self.states = []

    def observe(self, index, now, value, velocity):
        stop = self.teacher[index+1]
        while self.student[len(self.states)] < stop:
            delta = self.student[len(self.states)] - now
            state = value if delta == 0. else value.astype(velocity.dtype) + delta * velocity
            self.states.append(np.array(state)[0].astype(np.float16))

    def finish(self, value):
        if len(self.states) != len(self.student)-1:
            raise ValueError("Incomplete Teacher trajectory at required student times")
        return np.stack([*self.states, np.array(value)[0].astype(np.float16)])


def conditioned(prep, case, cloth, shape, *, replicate_scene=False):
    scene, pose, garment, garment_pose, padding = prep.canvas(case, cloth, shape)
    pads = padding.pad_fn.padding_mem
    if replicate_scene and any(pads):
        left, top, right, bottom = pads
        scene = cv2.copyMakeBorder(padding.unpad(scene), top, bottom, left, right, cv2.BORDER_REPLICATE)
    return dict(zip(CANVAS_FIELDS, (scene, pose, garment, garment_pose, np.array(pads)), strict=True)), padding


def waist_up_window(image, points):
    """Remove full-body and side padding before the ordinary Hybrid ROI."""
    width, height = image.size
    pixels = points[:, :2] * (width, height)
    visible = in_frame_landmarks(points)
    shoulders = pixels[11:13]
    if not visible[11:13].all():
        return image, points, (0, 0, width, height)
    center = shoulders.mean(axis=0)
    span = np.linalg.norm(shoulders[0]-shoulders[1])
    hips = pixels[23:25]
    bottom = center[1]+1.90*span
    if visible[23:25].all() and points[23:25, 3].min() >= .55:
        bottom = max(bottom, hips[:, 1].max()+.55*span)
    arm = pixels[13:17][visible[13:17]]
    relevant = arm[(arm[:, 1] <= bottom) & (np.abs(arm[:, 0]-center[0]) <= 1.55*span)]
    head = pixels[:11][visible[:11]]
    top = center[1]-1.18*span
    if len(head):
        top = min(top, head[:, 1].min()-.52*span)
    left, right = center[0]-.99*span, center[0]+.99*span
    if len(relevant):
        left = min(left, relevant[:, 0].min()-.12*span)
        right = max(right, relevant[:, 0].max()+.12*span)
    box = (max(0, int(np.floor(left))), max(0, int(np.floor(top))),
           min(width, int(np.ceil(right))), min(height, int(np.ceil(bottom))))
    if box[2] <= box[0] or box[3] <= box[1]:
        return image, points, (0, 0, width, height)
    return image.crop(box), crop_points(points, box, width, height), box


def qc_result(row, case, raw, final, old_phase, alpha, edited, maps, raw_shape, garment):
    x0, y0, x1, y1 = case["roi"]
    roi = np.s_[y0:y1, x0:x1]
    erased = np.zeros(final.shape[:2], bool)
    erased[roi] = edited[roi] if edited.shape == erased.shape else edited
    masks = case["old_maps"]
    original = case["rgb"]
    old_clothes = (masks[..., 4] >= .50) & erased
    residue = structured_old_clothes(original, final, old_clothes)
    black = black_pad_spill(original[roi], raw[roi], final[roi], alpha[roi], maps[roi][..., 4], garment)
    seam = seam_rgb(original, final, erased, alpha, masks, maps)
    shape = garment_shape(case, maps, "tank_top" if row.get("sleeveless_target") else row["garment_category"])
    reasons = set(raw_shape.get("strong_mismatch_reasons", ())) | set(shape.get("strong_mismatch_reasons", ()))
    if not case["framing"]["half_body_supported"]:
        reasons.add("upper_body_not_visible")
    if old_phase["face_alpha"] != 0.:
        reasons.add("face_alpha")
    if old_phase["top_black_wedge_pixels"] or black:
        reasons.add("black_padding_spill")
    if old_phase["background_psnr_db"] is None or old_phase["background_psnr_db"] < 35.:
        reasons.add("composited_background_psnr")
    if residue is not None and residue >= .15:
        reasons.add("severe_structured_old_clothes")
    if seam > 12.:
        reasons.add("disocclusion_seam")
    return {**old_phase, "structured_old_clothes_ratio": residue, "old_clothes_review_flag": residue is not None and residue >= .05,
            "black_padding_spill_pixels": black,
            "seam_rgb_p95": seam, "raw_shape": raw_shape, "composite_shape": shape, "rejections": sorted(reasons)}


def verify_raw_canvas(folder, receipt, review):
    raw = folder / "teacher-raw.png"
    if (review["raw_sha256"] != receipt["files"][raw.name] or sha256(raw) != review["raw_sha256"]
            or review["roi_ltrb"] != receipt["roi_ltrb"]):
        raise ValueError(f"Raw canvas review does not match the Teacher output: {folder.name}")
    for file, (height, width) in (("trajectory.npz", NATIVE), ("fast-condition.npz", FAST)):
        path = folder / file
        if sha256(path) != receipt["files"][file]:
            raise ValueError(f"Teacher canvas checksum mismatch: {path}")
        with np.load(path, allow_pickle=False) as arrays:
            shapes = ((height, width, 3), (height, width, 1), (height, width, 3), (height, width, 1), (4,))
            if any(arrays[key].shape != shape or not np.isfinite(arrays[key]).all()
                   for key, shape in zip(CANVAS_FIELDS, shapes, strict=True)):
                raise ValueError(f"Invalid Teacher conditioning dimensions: {path}")
            left, top, right, bottom = arrays["padding_ltrb"]
            if min(left, top, right, bottom) < 0 or left + right >= width or top + bottom >= height:
                raise ValueError(f"Invalid Teacher canvas padding: {path}")
            if file == "trajectory.npz":
                states, times, masks = arrays["student_states"], arrays["student_times"], arrays["masks"]
                if (states.shape != (4, height, width, 3) or not np.isfinite(states).all()
                        or times.shape != (4,) or times[0] != 0 or times[-1] != 1 or not (np.diff(times) > 0).all()
                        or masks.shape != (height, width, 3) or not masks[..., 0].any()):
                    raise ValueError(f"Invalid Teacher trajectory: {path}")


def validate_review(output, candidates):
    decisions = read_lines(output / "visual-review.jsonl")
    by_name = {item["name"]: item for item in decisions}
    if len(by_name) != len(decisions) or by_name.keys() - {row["name"] for row in candidates}:
        raise ValueError("Duplicate or unexpected visual decisions")
    raw_path = output / "raw-review.jsonl"
    raw_reviews = read_lines(raw_path) if raw_path.is_file() else []
    raw_by_name = {item["name"]: item for item in raw_reviews}
    if len(raw_by_name) != len(raw_reviews) or raw_by_name.keys() - by_name.keys():
        raise ValueError("Unexpected or duplicate review of a raw Teacher canvas")
    accepted, rejected, pending = [], [], []
    for row in candidates:
        folder = output / row["name"]
        receipt_path = folder / "teacher.json"
        if not receipt_path.is_file():
            continue
        receipt = json.loads(receipt_path.read_text())
        decision = by_name.get(row["name"])
        reasons = set(receipt["qc"]["rejections"])
        hard = reasons - REVIEWABLE
        if hard:
            rejected.append({"name": row["name"], "reasons": sorted(hard), "sample_id": row["sample_id"]})
            continue
        if "trajectory.npz" not in receipt["files"] or "fast-condition.npz" not in receipt["files"]:
            rejected.append({"name": row["name"], "reasons": ["missing_teacher_trajectory"], "sample_id": row["sample_id"]})
            continue
        if reasons and decision is None:
            pending.append({"name": row["name"], "reasons": sorted(reasons), "sample_id": row["sample_id"]})
            continue
        checksum = sha256(receipt_path)
        if decision is not None and (decision.get("teacher_sha256") != checksum or set(decision["fields"]) != set(VISUAL_FIELDS)):
            raise ValueError(f"Visual decision lacks the current receipt and all per-part labels: {row['name']}")
        failed = [field for field in VISUAL_FIELDS if decision is not None and decision["fields"][field] != "pass"]
        raw = raw_by_name.get(row["name"])
        raw_pass = raw is not None and raw["verdict"] == "pass"
        if raw_pass:
            if (not failed or set(failed) - {"old_clothing_erased", "identity_and_scene"}
                    or raw["teacher_sha256"] != checksum or not raw.get("notes")):
                raise ValueError(f"Raw approval must address a verified composite-only rejection: {row['name']}")
            verify_raw_canvas(folder, receipt, raw)
        if failed and not raw_pass:
            rejected.append({"name": row["name"], "reasons": ["visual_" + field for field in failed], "sample_id": row["sample_id"]})
        else:
            accepted.append({**row, "artifacts": receipt["files"], "teacher_sha256": checksum,
                             "qc_approval": "raw_canvas_visual" if raw_pass else "automatic_and_visual" if decision else "automatic"})
    categories = Counter(row["garment_category"] for row in accepted)
    write_jsonl(output / "accepted.jsonl", accepted)
    write_jsonl(output / "rejected.jsonl", rejected)
    write_jsonl(output / "pending-visual.jsonl", pending)
    write_json(output / "acceptance.json", {"accepted": len(accepted), "reviewed": len(decisions), "candidates": len(candidates),
        "rejected": len(rejected), "pending_visual": len(pending), "by_category": dict(categories),
        "raw_reclaimed": sum(row["qc_approval"] == "raw_canvas_visual" for row in accepted),
        "ready_for_training": len(accepted) >= MIN_TRAIN_PAIRS,
        "target_reached": len(accepted) >= TARGET_TRAIN_PAIRS, "min_train_pairs": MIN_TRAIN_PAIRS,
        "accepted_manifest_sha256": sha256(output / "accepted.jsonl")})


def write_sheets(output, rows):
    groups = defaultdict(list)
    for row in rows:
        if (output / row["name"] / "teacher.json").is_file():
            groups[row["garment_category"]].append(row["name"])
    columns = (("Garment", "garment.png"), ("Person", "wider-source.png"), ("Raw", "teacher-raw.png"),
               ("Composite", "teacher-composite.png"))
    for category, keys in groups.items():
        for first in range(0, len(keys), 8):
            panel(output, keys[first:first+8], f"review-{category}-{first//8+1:02d}.jpg", columns)


@torch.inference_mode()
def label(args, candidates):
    import mlx.core as mx

    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("The M5 Teacher requires pinned Base FASHN weights")
    cpp_threads = 2
    cv2.setNumThreads(1)
    torch.set_num_threads(cpp_threads)
    _, pose, _ = upstream(str(args.source))
    parser = SemanticParser()
    composer = HybridConditioner(parser, local_pose_detector(pose, args.weights), str(args.source))
    poses = {row["sample_id"]: path for row, _, path in source_crops(Path("artifacts_archive")) if path is not None}
    default = open_image(args.garments / candidates[0]["garment_path"], "RGBA")
    runtime = MlxFashn(args.weights, default, str(args.source), shape=NATIVE, load_pose_detector=False,
                       cache_limit_mib=args.cache_limit_mib)
    schedule = runtime.utils.get_rf_schedule(20, mu=1.5)
    student_times = runtime.utils.get_rf_schedule(3, mu=1.5)
    records = []
    counts = Counter()
    for row in candidates:
        name = row["name"]
        folder = args.output / name
        folder.mkdir(parents=True, exist_ok=True)
        receipt_path = folder / "teacher.json"
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            if receipt["sample_id"] != row["sample_id"] or any(sha256(folder / key) != value for key, value in receipt["files"].items()):
                raise ValueError(f"Cached Teacher assets changed: {name}")
        elif ((args.limit is None or counts["new"] < args.limit)
              and (args.deadline is None or time() < args.deadline)):
            sample_started = perf_counter()
            print(f"START {name} {row['garment_category']}", flush=True)
            try:
                files = {Path(row["parent_path"]): row["parent_sha256"], poses[row["person_id"]]: row["pose_sha256"],
                         args.garments / row["garment_path"]: row["garment_sha256"]}
                if any(sha256(path) != checksum for path, checksum in files.items()):
                    raise ValueError(f"Curated input changed: {name}")
                original = open_image(Path(row["parent_path"]), "RGB")
                garment = open_image(args.garments / row["garment_path"], "RGBA")
                points = crop_points(np.load(poses[row["person_id"]], allow_pickle=False), row["parent_content_ltrb"], *original.size)
                original = original.crop(row["parent_content_ltrb"])
                original, points, waist_window = waist_up_window(original, points)
                case = composer.prepare(np.asarray(original), points, row["garment_category"], repair_shape=not args.maskless, preserve_hem=True,
                                        known_outerwear=row["outerwear_title"], sleeveless=row.get("sleeveless_target", False))
                if args.maskless:
                    case["conditioned_rgb"] = case["official_rgb"]
                    case["contour_erasure"] = False
                data, padding = conditioned(composer, case, garment, NATIVE, replicate_scene=args.maskless)
                tokens = runtime.patch(runtime.pixels(np.concatenate((data["garment"], data["garment_pose"]), axis=-1)[None]),
                                       "garment_embedder")
                noise = pack_noise([row["seed"]], NATIVE, "cpu", torch.float32).permute(0, 2, 3, 1).numpy()
                trajectory = EulerTargets(schedule, student_times)
                start = perf_counter()
                value = runtime.euler(mx.array(noise, dtype=mx.float16), runtime.pixels(data["scene"][None]),
                                      runtime.pixels(data["pose"][None]), schedule, garment=tokens, guidance=1.5, observe=trajectory.observe)
                elapsed = perf_counter()-start
                x0, y0, x1, y1 = case["roi"]
                crop = np.s_[y0:y1, x0:x1]
                generated, _ = model_image(runtime, value, padding, (x1-x0, y1-y0))
                raw = paste_raw(case, generated)
                raw_maps = sized_maps(parser(raw), original.size)
                final, alpha, edited, qc = composite_for_reference("R4" if case["contour_erasure"] else "R1", case, raw, generated,
                                                                   parser, raw_maps)
                maps = sized_maps(parser(final), original.size)
                category = "tank_top" if row.get("sleeveless_target") else row["garment_category"]
                raw_shape = garment_shape(case, raw_maps, category)
                evidence = qc_result(row, case, raw, final, qc, alpha, edited, maps, raw_shape, garment)
                original.save(folder / "wider-source.png")
                garment.save(folder / "garment.png")
                Image.fromarray(raw).save(folder / "teacher-raw.png")
                Image.fromarray(final).save(folder / "teacher-composite.png")
                names = ["wider-source.png", "garment.png", "teacher-raw.png", "teacher-composite.png"]
                fabric = (raw_maps[crop][..., 4] >= .45) & ~case["exclusion"]
                _, _, fabric_w, fabric_h = cv2.boundingRect(fabric.astype(np.uint8))
                trajectory_supported = min(fabric_w, fabric_h) >= 36 and fabric.mean() >= .02
                if not trajectory_supported:
                    evidence["rejections"].append("insufficient_visible_garment")
                if trajectory_supported:
                    skin = (raw_maps[crop][..., 2] >= .45) & ~case["exclusion"]
                    old = (case["old_maps"][crop][..., 4] >= .44) & case["mask"]
                    logo = print_mask(np.asarray(generated), fabric)
                    masks = padding(np.stack((fabric, logo, old & skin & ~fabric), -1).astype(np.uint8), interpolation=cv2.INTER_NEAREST_EXACT)
                    fast, _ = conditioned(composer, case, garment, FAST, replicate_scene=args.maskless)
                    np.savez_compressed(folder / "trajectory.npz", **data, student_states=trajectory.finish(value),
                                        student_times=np.array(student_times), masks=masks)
                    np.savez_compressed(folder / "fast-condition.npz", **fast)
                    names += ["trajectory.npz", "fast-condition.npz"]
                receipt = {"name": name, "sample_id": row["sample_id"], "garment_category": row["garment_category"],
                           "seed": row["seed"], "roi_ltrb": case["roi"], "framing": case["framing"],
                           "waist_window_ltrb": waist_window, "base_sha256": BASE_SHA256,
                           "model": "M5 MLX FP16 native 20-step Hybrid Official", "model_seconds": elapsed,
                           "segmentation_free": args.maskless, "replicate_scene_padding": args.maskless,
                           "contour_erasure": case["contour_erasure"], "qc": evidence,
                           "files": {file: sha256(folder / file) for file in names}}
            except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError, cv2.error) as error:
                receipt = {"name": name, "sample_id": row["sample_id"], "garment_category": row["garment_category"],
                           "model_seconds": perf_counter()-sample_started, "files": {},
                           "qc": {"rejections": ["sample_processing_error"], "error": str(error)}}
            write_json(receipt_path, receipt)
            counts["new"] += 1
            mx.clear_cache()
        else:
            continue
        records.append(receipt)
        counts["automatic_pass"] += not receipt["qc"]["rejections"]
        write_json(args.output / "teacher-progress.json", {"candidates": len(candidates), "attempted": len(records),
            "automatic_pass": counts["automatic_pass"], "seconds": sum(item["model_seconds"] for item in records),
            "mlx_peak_bytes": mx.get_peak_memory()})
        print(f"{name} {receipt['model_seconds']:.1f}s {receipt['qc']['rejections']}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--mode", choices=("label", "sheets", "review"), required=True)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--cache-limit-mib", type=int, default=768)
    cli.add_argument("--deadline", type=float, help="Stop starting new labels at this Unix timestamp")
    cli.add_argument("--maskless", action="store_true", help="Render unmasked Native Teacher with replicated scene padding")
    for name, path in {"weights": ".cache/v4-fashn-weights", "source": ".cache/fashn-src/src/fashn_vton",
                       "garments": "data/garments_v60"}.items():
        cli.add_argument(f"--{name}", type=Path, default=Path(path))
    args = cli.parse_args()
    candidates = read_lines(args.output / "candidates.jsonl")
    if not 50 <= len(candidates) <= 120 or len({row["sample_id"] for row in candidates}) != len(candidates):
        raise ValueError("Expected 50–120 distinct curated candidates")
    if args.mode == "label":
        label(args, candidates)
    elif args.mode == "sheets":
        write_sheets(args.output, candidates)
    else:
        validate_review(args.output, candidates)
