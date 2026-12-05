"""Audit preserved FASHN labels and produce V3.0's decomposed supervision."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from training.archive import read_lines, sha256, write_json

FLOW = "flow_photoreal"
KERNEL = np.ones((3, 3), dtype=np.uint8)


def photograph(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def smooth(mask):
    return cv2.GaussianBlur(mask.astype(np.float32), (3, 3), .65)


def pose_regions(points, height, width):
    coords = points[:, :2] * (width, height)
    left, right = coords[11:13]
    center = (left + right) / 2
    shoulder = left - right
    span = max(float(np.linalg.norm(shoulder)), 1.)
    across = shoulder / span
    down = np.array([-across[1], across[0]])
    valid = (points[:, 3] >= .35) & ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all(1)
    face_indices = valid[:11] & (points[:11, 1] >= .03) & (points[:11, 1] <= .85)
    face = coords[:11][face_indices]
    normal = np.dot(center - face.mean(0), down) if len(face) else 0
    if (normal if abs(normal) > .06 * span else down[1]) < 0:
        down = -down
    y, x = np.ogrid[:height, :width]
    horizontal = ((x - center[0]) * across[0] + (y - center[1]) * across[1]) / span
    vertical = ((x - center[0]) * down[0] + (y - center[1]) * down[1]) / span
    arms = np.zeros((height, width), np.uint8)
    for a, b in ((11, 13), (12, 14), (13, 15), (14, 16), (15, 19), (16, 20)):
        if points[a, 3] > .25 and points[b, 3] > .23:
            cv2.line(arms, tuple(coords[a].astype(int)), tuple(coords[b].astype(int)), 1,
                     max(2, round(span * (.52 if a < 13 else .34))))
    torso = (np.abs(horizontal) <= .88) & (vertical >= -.23) & (vertical <= 1.68)
    core = (np.abs(horizontal) <= .30) & (vertical >= .14) & (vertical <= .65)
    upper_body = torso | arms.astype(bool)
    if len(face):
        centered = (face - center) / span
        face_h, face_v = centered @ across, centered @ down
        left_h, right_h = face_h.min() - .22, face_h.max() + .22
        top, bottom = face_v.min() - .27, min(-.14, face_v.max() + .26)
    else:
        left_h, right_h, top, bottom = -.44, .44, -.86, -.14
    head = (horizontal >= left_h) & (horizontal <= right_h) & (vertical >= top) & (vertical <= bottom)
    face_roi = np.zeros((height, width), np.uint8)
    if len(face) >= 3:
        cv2.fillConvexPoly(face_roi, cv2.convexHull(np.round(face).astype(np.int32)), 1)
        radius = max(3, round(.075 * span) | 1)
        face_roi = cv2.dilate(face_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius)))
    head_sample = face_roi.astype(bool) & (vertical <= -.16)
    chest = (np.abs(horizontal) < .57) & (vertical >= -.04) & (vertical <= .78)
    return core, torso, upper_body, arms.astype(bool), head, head_sample, chest, len(face), span


def decomposed_targets(person, teacher, points):
    core, torso, body, arms, head, face, chest, n_face, span = pose_regions(points, *person.shape[:2])
    expanded = cv2.dilate(body.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max(5, round(.45 * span) | 1),) * 2)).astype(bool)
    source = person.astype(np.float32) / 255
    target = teacher.astype(np.float32) / 255
    r, g, b = target.transpose(2, 0, 1)
    high, low = target.max(2), target.min(2)
    graphite = (high <= .57) & (high - low < .17)
    hsv = cv2.cvtColor(teacher, cv2.COLOR_RGB2HSV)
    diff = np.abs(source - target).mean(2)
    orange_color = (r > .29) & (r > 1.38 * g) & (g > 1.28 * b) & (r - g > .105)
    orange = orange_color & (hsv[..., 0] <= 22) & (hsv[..., 1] >= 112) & chest & (diff > .032)
    # Favor the actual ink islands, rather than warm skin on forearms and hands.
    count, orange_ids, orange_stats, orange_centers = cv2.connectedComponentsWithStats(orange.astype(np.uint8))
    if count > 1:
        areas = orange_stats[:, cv2.CC_STAT_AREA]
        boxes = orange_stats[:, cv2.CC_STAT_WIDTH:cv2.CC_STAT_HEIGHT + 1]
        nearby_dark = cv2.dilate((graphite & (diff > .035)).astype(np.uint8), np.ones((7, 7), np.uint8))
        dark_support = np.bincount(orange_ids[nearby_dark > 0], minlength=count)
        viable = (areas > max(3, .00006 * span * span)) & (areas < .11 * span * span)
        viable &= (boxes[:, 1] < .36 * span) & (dark_support > .20 * areas)
        viable[0] = False
        if viable.any():
            main = np.where(viable, areas, 0).argmax()
            near = np.linalg.norm(orange_centers - orange_centers[main], axis=1) <= .28 * span
            orange = (viable & near)[orange_ids]
        else:
            orange[:] = False
    change = diff
    # Untouched dark walls, hair, pants and forearms are weak cloth evidence.
    changed_hull = cv2.dilate((change > .046).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    skin = (r > .20) & (r - b > .065) & (r >= .99 * g) & ~orange
    plausible = ((graphite & ~skin & changed_hull) | orange) & (torso | (arms & (change > .065))) & ~head
    plausible = cv2.morphologyEx(plausible.astype(np.uint8), cv2.MORPH_CLOSE, KERNEL)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(plausible)
    fabric = np.zeros(plausible.shape, dtype=bool)
    if count > 1:
        core_support = np.bincount(labels[core | orange], minlength=count)
        viable = (stats[:, cv2.CC_STAT_AREA] > max(8, .002 * span * span)) & (core_support > 2)
        viable[0] = False
        fabric = viable[labels]
    fabric &= ~head
    # Fill arm holes only in the full cloth hull used by the warp, not in visible-fabric supervision.
    hull = np.zeros(plausible.shape, np.uint8)
    contours, _ = cv2.findContours(fabric.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.fillPoly(hull, contours, 1)
        # Small skin gaps between disconnected cloth components should remain inside the warp hull.
        gap = max(3, round(span * .07) | 1)
        hull = cv2.morphologyEx(hull, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
    fg = arms & skin & (cv2.dilate(hull, np.ones((7, 7), np.uint8)) > 0) & ~fabric
    erase = (change > .065) & expanded & ~fabric
    logo = orange & fabric & torso
    masks = dict(fabric=smooth(fabric), hull=smooth(hull), fg=smooth(fg),
                 erase=smooth(erase), logo=logo.astype(np.float32))
    for value in masks.values():
        value[head] = 0
    masks["erase"] *= 1 - masks["fabric"]
    return masks, dict(core=core, outer=~(expanded | fabric | head), face=face, n_face=n_face)


def psnr(left, right, mask):
    if not np.any(mask):
        return None
    delta = (left[mask].astype(np.float32) - right[mask].astype(np.float32)) / 255
    return float(-10 * np.log10(max(1e-10, float(np.square(delta).mean()))))


def qc_v30(person, teacher, points):
    """Treat clipped noses, clipped hips, and erased cuffs as valid input."""
    failures, stats = [], {}
    if points is None or points.shape != (33, 4) or not np.isfinite(points).all():
        return ["missing_pose"], stats, None
    if person.shape != teacher.shape or person.ndim != 3 or teacher.std() < 5:
        return ["bad_or_blank_teacher"], stats, None
    coords = points[11:13, :2]
    span = float(np.linalg.norm((coords[0] - coords[1]) * [1., person.shape[0] / person.shape[1]]))
    if points[11:13, 3].min() < .35 or span < .12:
        return ["missing_shoulders"], {"shoulder_span": span}, None
    masks, rois = decomposed_targets(person, teacher, points)
    cloth_core = rois["core"] & (masks["fabric"] > .5) & (masks["logo"] < .5)
    graphite = teacher[cloth_core]
    luma = float((graphite @ [.2126, .7152, .0722]).mean() / 255) if len(graphite) else None
    face = psnr(person, teacher, rois["face"]) if rois["n_face"] >= 3 else None
    background = psnr(person, teacher, rois["outer"])
    stats.update(shoulder_span=span, visible_face_points=rois["n_face"], face_psnr=face,
                 outer_background_psnr=background, graphite_mean_luma=luma,
                 fabric_fraction=float((masks["fabric"] > .5).mean()), logo_pixels=int(masks["logo"].sum()))
    if face is not None and face < 23:
        failures.append("face_identity")
    if background is not None and background < 22:
        failures.append("outer_background")
    if luma is None or not .08 <= luma <= .48 or stats["fabric_fraction"] < .012:
        failures.append("missing_graphite_fabric")
    return failures, stats, masks


def save_masks(folder, points, masks):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "pose33.npy", points)
    for name, value in masks.items():
        Image.fromarray(np.rint(value * 255).astype(np.uint8)).save(folder / f"{name}.png")


def load_candidate(root, row):
    sample = row["sample_id"]
    datasets = root / "v20/datasets"
    if row.get("truth_reused_from"):
        folder = root / "datasets/teacher_pairs" / sample
        person, target = folder / "person.png", folder / "teacher.png"
        return person, target, np.load(folder / "pose33.npy", allow_pickle=False)
    raw = datasets / "rejected_qc" / sample / "teacher.png"
    if raw.is_file():
        person = root / "datasets/flow_v12_assets/extracted_frames_576x864" / row["file"]
        points = row.get("pose_33")
        return person, raw, np.asarray(points, dtype=np.float32) if points is not None else None
    folder = datasets / "teacher_pairs" / sample
    return folder / "person.png", folder / "teacher.png", np.load(folder / "pose33.npy", allow_pickle=False)


def restore_pose(image, poses):
    # A translated padded image makes a shoulder-level close-up detectable by the pose model.
    points = poses(image)
    if points is None:
        h, w = image.shape[:2]
        pad = round(.27 * h)
        padded = cv2.copyMakeBorder(image, pad, pad, 0, 0, cv2.BORDER_REPLICATE)
        points = poses(padded)
        if points is not None:
            points[:, 1] = (points[:, 1] * (h + 2 * pad) - pad) / h
            outside = ((points[:, :2] < 0) | (points[:, :2] > 1)).any(1)
            points[outside, 3] = .01
    return points


def bulk_source(row):
    provenance = " ".join(str(row.get(key, "")) for key in ("job_id", "prompt", "category")).lower()
    return any(word in provenance for word in ("hoodie", "puffy", "fleece", "puffer", "wide sleeves", "overshirt"))


def rescue(root, archive):
    historical = read_lines(root / "v20/datasets/dataset_manifest.jsonl")
    by_job = {}
    blind = root / "datasets/blind_test_6"
    blind_hashes = {sha256(path) for path in blind.rglob("*") if path.suffix.lower() in (".png", ".jpg", ".jpeg")}
    for row in historical:
        group = row.get("job_id", row["identity"])
        if by_job.setdefault(group, row["split"]) != row["split"]:
            raise ValueError(f"Clip {group} crosses dataset splits")
    from training.teacher_factory import PoseReader
    import threading
    local = threading.local()

    def inspect(row):
        sample = row["sample_id"]
        source_path, teacher_path, points = load_candidate(root, row)
        source, teacher = photograph(source_path), photograph(teacher_path)
        if points is None:
            if not hasattr(local, "poses"):
                local.poses = PoseReader()
            points = restore_pose(source, local.poses)
        failures, stats, masks = qc_v30(source, teacher, points)
        if row["input_sha256"] in blind_hashes or sha256(source_path) in blind_hashes:
            raise ValueError(f"Static blind example was present in candidate pool: {sample}")
        accepted = not failures and row["split"] != "blind_video_test"
        reused = bool(row.get("truth_reused_from"))
        rescued = accepted and not row.get("accepted")
        category = "rescued_flow_pairs" if rescued else ("held_out_flow_pairs" if row["split"] == "blind_video_test" else "teacher_pairs")
        folder = archive / "datasets" / category / sample
        if masks is not None and (accepted or row["split"] == "blind_video_test"):
            save_masks(folder, points, masks)
            # Deterministic byte-for-byte copies keep source/Teacher lineage verifiable.
            import shutil
            shutil.copyfile(source_path, folder / f"person{source_path.suffix}")
            shutil.copyfile(teacher_path, folder / "teacher.png")
        keep_keys = ("sample_id", "split", "source_kind", "identity", "job_id", "frame_index", "license",
                     "source", "input_sha256", "teacher_revision", "camera_projection", "category")
        record = {key: row[key] for key in keep_keys if key in row}
        return {**record, "accepted": accepted, "old_accepted": bool(row.get("accepted")), "reused": reused,
                "rescued": rescued, "bulky_source": bulk_source(row), "qc_reasons": failures, "qc_metrics": stats,
                "pair": str(folder.relative_to(archive)) if folder.is_dir() else None,
                "person_name": f"person{source_path.suffix}",
                "historical_teacher": str(teacher_path.relative_to(root)),
                "historical_teacher_sha256": sha256(teacher_path),
                "v30_pose": points.tolist() if points is not None else None}

    cv2.setNumThreads(1)
    dataset = archive / "datasets"
    dataset.mkdir(parents=True, exist_ok=True)
    index = dataset / "dataset_manifest.jsonl"
    records = []
    with ThreadPoolExecutor(max_workers=6) as threads, index.with_suffix(".tmp").open("w") as stream:
        for number, record in enumerate(threads.map(inspect, historical), 1):
            records.append(record)
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            if number % 50 == 0:
                print(f"V3 QC step {number}/{len(historical)}", flush=True)
    index.with_suffix(".tmp").replace(index)
    report = {
        "historical_pairs_examined": len(records),
        "historical_nonaccepted_flow_examined": sum(not r["old_accepted"] and r["source_kind"] == FLOW for r in records),
        "accepted_by_split": dict(Counter(r["split"] for r in records if r["accepted"])),
        "rescued_by_split": dict(Counter(r["split"] for r in records if r["rescued"])),
        "bulky_train_by_job": dict(Counter(r.get("job_id", r["identity"]) for r in records
                                         if r["accepted"] and r["split"] == "train" and r["bulky_source"])),
        "reject_reasons": dict(Counter(reason for r in records for reason in r["qc_reasons"])),
        "held_out": sum(r["split"] == "blind_video_test" for r in records),
        "existing_flow_rediffused": 0, "manifest_sha256": sha256(index),
    }
    write_json(dataset / "rescue_summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts_archive"))
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive/v30"))
    rescue(**vars(parser.parse_args()))
