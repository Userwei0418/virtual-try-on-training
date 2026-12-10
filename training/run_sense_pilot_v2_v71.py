"""Run the approved U1 Pro pilot with a protected face and a wider edit matte."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from time import perf_counter

import cv2
import httpx
import numpy as np
from PIL import Image

from training import evaluate_u1pro_v71 as base

OUT = base.V71 / "u1pro-v2"
CACHE = base.V71 / "u1pro-pilot"
MODEL = "sensenova-u1-pro"
REUSED = ("pilot-001", "pilot-003", "pilot-013")
ERASE_PROMPT = (
    "必须彻底脱掉原人像所有旧外层西装、夹克、开衫、围巾、旧内搭和手腕针织袖口。"
    "只保留图二的一件目标上衣。领口、袖口、下摆不得留下旧布、旧袋、拉链或口袋残片。"
    "只擦除服装，人物原有手表、真实手部、下装与背景保持原样。"
)


class ProV2Qc(base.LocalQc):
    mean_residual_limit = 3.5
    max_residual_limit = 6.
    face_lpips_limit = .15

    def edit_alpha(self, source, moved, old, new, person, face):
        h, w = source.shape[:2]
        xy = person[:, :2] * (w, h)
        cx, sy = xy[11:13].mean(axis=0)
        span = max(1., np.linalg.norm(xy[11] - xy[12]))
        hips = xy[23:25, 1]
        bottom = sy + 2.1 * span
        if person[23:25, 3].min() >= .55 and sy + .8 * span < hips.mean() < h:
            bottom = hips.max() + .44 * span
        y, x = np.ogrid[:h, :w]
        torso = (abs(x - cx) <= 1.65 * span) & (y >= sy - .54 * span) & (y <= bottom)
        arms = np.zeros((h, w), np.uint8)
        valid = (person[:, 3] >= .40) & np.all((person[:, :2] >= -.12) & (person[:, :2] <= 1.12), axis=1)
        pixels = np.rint(xy).astype(int)
        for shoulder, elbow, wrist in ((11, 13, 15), (12, 14, 16)):
            for a, b, radius in ((shoulder, elbow, .16), (elbow, wrist, .13)):
                if valid[[a, b]].all():
                    cv2.line(arms, tuple(pixels[a]), tuple(pixels[b]), 1, max(3, round(2 * radius * span)))
            if valid[wrist]:
                cv2.circle(arms, tuple(pixels[wrist]), max(2, round(.14 * span)), 1, -1)
        neck = (abs(x - cx) <= .34 * span) & (y >= sy - .50 * span) & (y <= sy + .16 * span)
        old_clothes = (old[..., 4] >= .28) & torso
        differences = cv2.absdiff(source, moved).max(axis=-1) >= 8
        new_clothes = (new[..., 4] >= .30) & differences & (torso | (arms != 0))
        foreground = old_clothes | (arms != 0) | neck | new_clothes
        alpha = padded_edit_alpha(foreground, face)
        # Source hair and visible hands stay sharp. Old sleeve pixels near
        # the wrists remain editable when the source parser identifies fabric.
        alpha[(old[..., 1] >= .57) & (old[..., 4] < .20)] = 0.
        return alpha


def padded_edit_alpha(foreground, face):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))
    wide = cv2.dilate(foreground.astype(np.uint8), kernel).astype(np.float32)
    alpha = cv2.GaussianBlur(wide, (21, 21), sigmaX=10 / 3, borderType=cv2.BORDER_REPLICATE)
    alpha[face] = 0.
    return np.clip(alpha, 0., 1.)


def reuse_inputs():
    for name in REUSED:
        donor = CACHE / name
        receipt = base.read_json(donor / "edit-receipt.json")
        raw = donor / "u1pro-raw.png"
        if base.sha256(raw) != receipt["raw_sha256"]:
            raise ValueError(f"Cached U1 Pro output changed: {name}")
        output = OUT / name
        output.mkdir(exist_ok=True)
        for path in (raw, donor / "edit-receipt.json"):
            destination = output / path.name
            if not destination.exists():
                os.link(path, destination)
            if base.sha256(destination) != base.sha256(path):
                raise ValueError(f"Mismatched reused asset: {name}")


def inputs(row):
    before = base.SOURCE / row["name"]
    with Image.open(before / "wider-source.png") as person, Image.open(before / "garment.png") as garment:
        return person.convert("RGB"), garment.convert("RGBA")


def edit_case(client, key, row):
    person, garment = inputs(row)
    output = OUT / row["name"]
    output.mkdir(exist_ok=True)
    file = output / "u1pro-raw.png"
    receipt = output / "edit-receipt.json"
    if file.is_file() and receipt.is_file():
        meta = base.read_json(receipt)
        if base.sha256(file) != meta["raw_sha256"]:
            raise ValueError("Cached edit SHA-256 mismatch")
        image = None
        if meta["aspect_valid"]:
            canvas, box, _ = base.edit_input(person)
            with Image.open(file) as raw:
                image = raw.convert("RGB").resize(canvas.size, Image.Resampling.LANCZOS).crop(box)
        return person, garment, image, meta["render_seconds"]
    start = perf_counter()
    extra = ERASE_PROMPT if row["focus"] in {"long_to_short", "high_to_crew"} else ""
    raw, image, size = base.edited_image(client, key, person, garment, row["focus"], extra_prompt=extra)
    seconds = perf_counter() - start
    base.save_png(raw, file)
    base.write_json(receipt, {"raw_sha256": base.sha256(file), "render_seconds": seconds,
                             "aspect_valid": image is not None, "requested_size": size, "editor": MODEL,
                             "prompt_revision": "v2-full-erasure" if extra else "v2-print"})
    return person, garment, image, seconds


def evaluate(client, key, qc, row, edit):
    start = perf_counter()
    report = {"name": row["name"], "focus": row["focus"], "passed": False, "rejections": []}
    try:
        person, garment, image, seconds = edit.result()
        start = perf_counter()
        report["render_seconds"] = seconds
        if image is None:
            report["rejections"].append("response_aspect_mismatch")
        else:
            result, measurements = qc.align(np.asarray(person), np.asarray(image), final_profile=True)
            report.update(measurements)
            if result is not None:
                aligned = Image.fromarray(result)
                base.save_png(aligned, OUT / row["name"] / "u1pro-aligned.png")
                report["judge"], report["judge_seconds"] = base.judge(
                    client, key, person, garment, aligned, row["focus"])
                report["rejections"].extend(f"flash_{part}" for part in base.FIELDS if not report["judge"][part])
                report["passed"] = not report["rejections"]
    except base.ApiError as error:
        report["rejections"].append(f"api_{error.status}")
    except (OSError, ValueError, KeyError, IndexError, cv2.error, httpx.RequestError):
        report["rejections"].append("invalid_case_output")
    report["total_seconds"] = perf_counter() - start + report.get("render_seconds", 0.)
    return report


def run(rows, key):
    qc = ProV2Qc()
    with httpx.Client(timeout=httpx.Timeout(180., connect=15.), follow_redirects=False, trust_env=False) as client:
        if MODEL not in base.verify_models(client, key):
            raise base.ApiError("u1_pro_unavailable")
        pending = []
        for row in rows:
            result = OUT / row["name"] / "result.json"
            if not result.is_file() or base.read_json(result).get("judge") is None:
                (OUT / row["name"]).mkdir(exist_ok=True)
                pending.append((row, result))
        with ThreadPoolExecutor(max_workers=2) as editors:
            edits = [editors.submit(edit_case, client, key, row) for row, _ in pending]
            for (row, path), edit in zip(pending, edits, strict=True):
                report = evaluate(client, key, qc, row, edit)
                base.write_json(path, report)
                base.report(rows, "running")
                print(row["name"], "PASS" if report["passed"] else "FAIL",
                      ", ".join(report["rejections"]), flush=True)
                for reason in ("api_401", "api_402", "api_403"):
                    if reason in report["rejections"]:
                        for waiting in edits:
                            waiting.cancel()
                        raise base.ApiError(reason)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", action="store_true")
    args = cli.parse_args()
    rows = base.cases()
    OUT.mkdir(parents=True, exist_ok=True)
    reuse_inputs()
    base.OUTPUT, base.EDITOR, base.FINAL_QC = OUT, MODEL, True
    base.write_json(OUT / "configuration.json", {
        "editor": MODEL, "editor_concurrency": 2, "reused_raw": list(REUSED),
        "foreground_dilation_px": 24, "outward_feather_px": 10, "face_alpha_max": 0.,
        "face_lpips_max": ProV2Qc.face_lpips_limit,
        "landmark_mean_max_px": ProV2Qc.mean_residual_limit, "landmark_max_px": ProV2Qc.max_residual_limit,
        "training_gate": 10, "visual_signoff_required": True,
    })
    if args.prepare:
        base.report(rows, "prepared")
        return 0
    key = os.getenv("TOKENPLAN_API_KEY")
    if not key:
        raise SystemExit("TOKENPLAN_API_KEY is missing")
    status = "finished"
    try:
        run(rows, key)
    except base.ApiError as error:
        status = f"blocked_{error.status}"
        print(status, flush=True)
    finally:
        base.report(rows, status)
        base.sheets(rows)
    return 0 if status == "finished" else 2


if __name__ == "__main__":
    raise SystemExit(main())
