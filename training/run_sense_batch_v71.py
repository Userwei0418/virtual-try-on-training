"""Verify the signed V7.1 seeds and render the pinned 80-pair training batch."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from training import evaluate_u1pro_v71 as base
from training.archive import read_lines, sha256, write_json
from training.resume_v60_inputs import write_jsonl
from training.run_sense_pilot_v2_v71 import ERASE_PROMPT, OUT as PILOT, ProV2Qc, REUSED

SEED = base.V71 / "seeds"
BATCH = base.V71 / "u1pro-batch80"
QUOTAS = {"long_to_short": 30, "high_to_crew": 20, "print": 30}
FORMAT_ERRORS = {"api_flash_schema_mismatch", "api_invalid_flash_json", "api_flash_empty_content", "api_invalid_json"}
GATE = {"anchor_indices": [2, 5, 0], "similarity_scale": [.92, 1.08],
        "mean_residual_max_px": 4., "max_residual_max_px": 6.5,
        "face_alpha_max": 0., "foreground_dilation_px": 24, "background_feather_px": 10,
        "flash_fields": list(base.FIELDS)}


class BatchQc(ProV2Qc):
    anchors = GATE["anchor_indices"]
    scale_bounds = tuple(GATE["similarity_scale"])
    clamp_translation = False
    mean_residual_limit = GATE["mean_residual_max_px"]
    max_residual_limit = GATE["max_residual_max_px"]
    face_lpips_limit = None

    def align(self, source, output, *, final_profile=True):
        aligned, report = super().align(source, output, final_profile=final_profile)
        if aligned is not None and report["face_psnr_db"] is None:
            report["rejections"].append("face_protection_mask_missing")
        return aligned, report


def open_images(folder):
    with Image.open(folder / "wider-source.png") as person, Image.open(folder / "garment.png") as garment:
        return person.convert("RGB"), garment.convert("RGBA")


def restore_raw(folder, person):
    receipt = base.read_json(folder / "edit-receipt.json")
    raw = folder / "u1pro-raw.png"
    editor = receipt.get("editor", base.EDITOR if folder.parent == PILOT and folder.name in REUSED else None)
    if editor != base.EDITOR or sha256(raw) != receipt["raw_sha256"]:
        raise ValueError(f"Invalid U1 Pro receipt for {folder.name}")
    if not receipt["aspect_valid"]:
        return None, receipt
    canvas, box, _ = base.edit_input(person)
    with Image.open(raw) as image:
        return image.convert("RGB").resize(canvas.size, Image.Resampling.LANCZOS).crop(box), receipt


def verdict_passed(verdict):
    return isinstance(verdict, dict) and all(verdict.get(field) is True for field in base.FIELDS)


def audit_seeds():
    from engine.livemirror_engine import sized_maps

    SEED.mkdir(parents=True, exist_ok=True)
    qc = BatchQc()
    approved, audit = [], []
    for row in base.cases():
        name = row["name"]
        folder = PILOT / name
        prior = base.read_json(folder / "result.json")
        verdict = prior.get("judge")
        result = {"name": name, "focus": row["focus"], "judge": verdict,
                  "flash_approved": verdict_passed(verdict), "passed": False}
        if result["flash_approved"]:
            source = base.SOURCE / name
            person, _ = open_images(source)
            image, receipt = restore_raw(folder, person)
            if image is None:
                raise ValueError(f"Signed seed has invalid aspect: {name}")
            rgb = np.asarray(person)
            _, measurements = qc.align(rgb, np.asarray(image))
            result.update(measurements)
            with Image.open(folder / "u1pro-aligned.png") as signed:
                target = np.asarray(signed.convert("RGB"))
            face = sized_maps(qc.parse(rgb), person.size)[..., 3] >= .40
            result["signed_face_pixel_changes"] = int(np.count_nonzero(np.any(target[face] != rgb[face], axis=1)))
            if not face.any() or result["signed_face_pixel_changes"]:
                result["rejections"].append("signed_face_pixels_changed_or_missing")
            result["passed"] = not result["rejections"]
            if result["passed"]:
                approved.append({**row, "supervision": "endpoint_rgb", "source_dir": str(source),
                                 "output_dir": str(folder), "teacher_sha256": sha256(folder / "u1pro-aligned.png"),
                                 "raw_sha256": receipt["raw_sha256"], "gate": result})
        audit.append(result)
    assert sum(x["flash_approved"] for x in audit) == 13, "Expected 13 manually signed Flash results"
    write_jsonl(SEED / "accepted.jsonl", approved)
    write_json(SEED / "seed-audit.json", {"gate": GATE, "cases": audit, "signed": 13,
                                          "accepted": len(approved), "by_focus": dict(Counter(x["focus"] for x in approved))})
    print(f"V7.1 seed enrollment: {len(approved)}/13 signed pairs passed.", flush=True)


def read_pinned_batch():
    manifest = BATCH / "candidates.jsonl"
    rows = read_lines(manifest)
    expected = base.read_json(BATCH / "candidate-summary.json")
    if sha256(manifest) != expected["manifest_sha256"]:
        raise ValueError("V7.1 candidate manifest changed")
    if [r["name"] for r in rows] != [f"batch-{i:03d}" for i in range(1, 81)] or Counter(
            r["focus"] for r in rows) != QUOTAS:
        raise ValueError("Expected 30 long-to-short, 20 high-to-crew and 30 print training pairs")
    for row in rows:
        if (row["split"], row["v60_role"], row["source_kind"], row["garment_license"]) != (
                "train", "train", "licensed_photo", "CC0-1.0"):
            raise ValueError("Batch contains an unapproved source")
        for filename, digest in row["input_files"].items():
            path = BATCH / row["name"] / filename
            if path.is_symlink() or sha256(path) != digest:
                raise ValueError(f"Input changed: {row['name']}/{filename}")
    return rows


def generate(client, key, row):
    folder = BATCH / row["name"]
    person, garment = open_images(folder)
    if (folder / "edit-receipt.json").is_file():
        native, receipt = restore_raw(folder, person)
        return person, garment, native, receipt["render_seconds"]
    start = perf_counter()
    extra = ERASE_PROMPT if row["focus"] != "print" else ""
    raw, native, size = base.edited_image(client, key, person, garment, row["focus"], extra_prompt=extra)
    seconds = perf_counter() - start
    base.save_png(raw, folder / "u1pro-raw.png")
    write_json(folder / "edit-receipt.json", {"raw_sha256": sha256(folder / "u1pro-raw.png"),
               "editor": base.EDITOR, "aspect_valid": native is not None, "requested_size": size,
               "render_seconds": seconds, "prompt_revision": "v71-signed", "input_files": row["input_files"]})
    return person, garment, native, seconds


def assess(client, key, qc, row, future):
    folder = BATCH / row["name"]
    report = {"name": row["name"], "focus": row["focus"], "passed": False, "rejections": []}
    try:
        person, garment, raw, seconds = future.result()
        report["render_seconds"] = seconds
        if raw is None:
            report["rejections"].append("response_aspect_mismatch")
            return report
        aligned, measured = qc.align(np.asarray(person), np.asarray(raw))
        report.update(measured)
        if aligned is None:
            return report
        result = Image.fromarray(aligned)
        base.save_png(result, folder / "u1pro-aligned.png")
        report["aligned_sha256"] = sha256(folder / "u1pro-aligned.png")
        report["judge"], report["judge_seconds"] = base.judge(client, key, person, garment, result, row["focus"])
        for field in base.FIELDS:
            if report["judge"][field] is not True:
                report["rejections"].append(f"flash_{field}")
        report["passed"] = not report["rejections"]
    except base.ApiError as error:
        report["rejections"].append(f"api_{error.status}")
    except (OSError, ValueError, IndexError, KeyError, cv2.error, httpx.RequestError):
        report["rejections"].append("invalid_case_output")
    return report


def sample_sheet(directory, rows, size=8):
    # Deliberately include both passing and rejected examples when available.
    by_outcome = {
        passed: [row for row in rows if row.get("passed") is passed]
        for passed in (True, False)
    }
    chosen = by_outcome[True][:size//2] + by_outcome[False][:size//2]
    chosen += [row for row in rows if row not in chosen][:size-len(chosen)]
    width, height = 280, 250
    sheet = Image.new("RGB", (4*width, 26+height*len(chosen)), (250, 250, 249))
    draw = ImageDraw.Draw(sheet)
    names = ("wider-source.png", "garment.png", "u1pro-raw.png", "u1pro-aligned.png")
    for j, title in enumerate(("Person", "Flat lay", "U1 Pro raw", "Registered and composited")):
        draw.text((j*width+12, 7), title, fill="black")
    for i, row in enumerate(chosen):
        y = 26+i*height
        folder = BATCH / row["name"]
        for j, name in enumerate(names):
            path = folder / name
            if not path.is_file():
                continue
            with Image.open(path) as image:
                white = Image.new("RGBA", image.size, "white")
                white.alpha_composite(image.convert("RGBA"))
                tile = ImageOps.contain(white.convert("RGB"), (width-8, height-24))
                sheet.paste(tile, (j*width+(width-tile.width)//2, y+(height-24-tile.height)//2))
        status = "PASS" if row["passed"] else "FAIL"
        draw.text((12, y+height-18), f"{row['name']}  {row['focus']}  {status}  {' / '.join(row['rejections'])[:125]}",
                  fill=(20, 100, 55) if row["passed"] else (140, 30, 35))
    sheet.save(directory, quality=90)


def progress_stats(reports, requested, status):
    by_focus = {focus: {"total": sum(r["focus"] == focus for r in reports),
                       "passed": sum(r["focus"] == focus and r["passed"] for r in reports)} for focus in QUOTAS}
    stats = {"status": status, "requested": requested, "completed": len(reports),
             "passed": sum(r["passed"] for r in reports), "by_focus": by_focus,
             "editor": base.EDITOR, "judge": base.JUDGE, "gate": GATE, "cases": reports}
    for key in ("render_seconds", "judge_seconds", "mean_keypoint_error_px"):
        values = [x[key] for x in reports if x.get(key) is not None]
        stats[f"mean_{key}"] = mean(values) if values else None
    return stats


def record_progress(rows, status):
    reports = [base.read_json(BATCH / row["name"] / "result.json") for row in rows
               if (BATCH / row["name"] / "result.json").is_file()]
    stats = progress_stats(reports, len(rows), status)
    write_json(BATCH / "progress.json", stats)
    n = len(reports)
    checkpoints = range(20, n+1, 20) if status == "complete" else ([n] if n and n % 20 == 0 else [])
    for stop in checkpoints:
        checkpoint = progress_stats(reports[:stop], len(rows), status if stop == n else "checkpoint")
        write_json(BATCH / f"progress-{stop:03d}.json", checkpoint)
        sample_sheet(BATCH / f"qc-sample-{stop:03d}.jpg", reports[stop-20:stop])
    if status == "complete":
        write_json(BATCH / "batch-summary.json", stats)


def render():
    key = os.environ.get("TOKENPLAN_API_KEY")
    if not key:
        raise SystemExit("TokenPlan credential is absent from the process environment")
    rows = read_pinned_batch()
    base.FINAL_QC = True
    qc = BatchQc()
    with httpx.Client(timeout=httpx.Timeout(185., connect=15.), follow_redirects=False, trust_env=False) as client:
        if base.EDITOR not in base.verify_models(client, key):
            raise base.ApiError("u1_pro_unavailable")
        pending = []
        for row in rows:
            receipt = BATCH / row["name"] / "result.json"
            report = base.read_json(receipt) if receipt.is_file() else {}
            if not report or any(
                    reason.startswith("api_") and (reason not in FORMAT_ERRORS or not report.get("aligned_sha256"))
                    for reason in report["rejections"]
            ):
                pending.append((row, receipt))
        with ThreadPoolExecutor(max_workers=2) as editors:
            jobs = [editors.submit(generate, client, key, row) for row, _ in pending]
            for (row, receipt), future in zip(pending, jobs, strict=True):
                report = assess(client, key, qc, row, future)
                write_json(receipt, report)
                record_progress(rows, "running")
                print(row["name"], "PASS" if report["passed"] else "FAIL", ", ".join(report["rejections"]), flush=True)
                if {"api_401", "api_402", "api_403"} & set(report["rejections"]):
                    for job in jobs:
                        job.cancel()
                    raise SystemExit("TokenPlan returned an authorization or billing error")
    record_progress(rows, "complete")


def repair_flash():
    """Retry invalid Flash formats on the exact previously reviewed composite."""
    rows = read_pinned_batch()
    repairs = []
    for row in rows:
        folder = BATCH / row["name"]
        receipt = folder / "result.json"
        report = base.read_json(receipt)
        if (report.get("aligned_sha256") and FORMAT_ERRORS & set(report["rejections"])
                and not (folder / "flash-initial-result.json").exists()):
            repairs.append((row, folder, receipt, report))
    if not repairs:
        return
    key = os.environ.get("TOKENPLAN_API_KEY")
    if not key:
        raise SystemExit("TokenPlan credential is needed for Flash format recovery")
    base.FINAL_QC = True
    with httpx.Client(timeout=httpx.Timeout(120., connect=15.), follow_redirects=False, trust_env=False) as client:
        for row, folder, receipt, report in repairs:
            person, garment = open_images(folder)
            output = folder / "u1pro-aligned.png"
            if sha256(output) != report["aligned_sha256"]:
                raise ValueError(f"Registered target changed: {row['name']}")
            with Image.open(output) as aligned:
                try:
                    verdict, seconds = base.judge(client, key, person, garment, aligned.convert("RGB"), row["focus"])
                except base.ApiError as error:
                    write_json(folder / "flash-repair.json", {"case": row["name"], "error": f"api_{error.status}"})
                    continue
            write_json(folder / "flash-initial-result.json", report)
            report["judge"] = verdict
            report["judge_seconds"] = seconds
            report["rejections"] = [reason for reason in report["rejections"] if reason not in FORMAT_ERRORS]
            report["rejections"].extend(f"flash_{field}" for field in base.FIELDS if verdict[field] is not True)
            report["passed"] = not report["rejections"]
            write_json(receipt, report)
            print(row["name"], "Flash format recovered", "PASS" if report["passed"] else "FAIL", flush=True)
    record_progress(rows, "complete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("seed", "render", "repair-flash"))
    {"seed": audit_seeds, "render": render, "repair-flash": repair_flash}[cli.parse_args().phase]()
