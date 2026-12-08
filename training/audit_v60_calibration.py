"""Re-composite already-rendered V6.0 calibration pairs on CPU."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from training.agnostic_v53 import apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import read_lines, sha256, write_json
from training.evaluate_agnostic_v52 import prepare
from training.evaluate_agnostic_v53 import quality_failures
from training.fashn_v15 import FashnV15, NATIVE, upstream
from training.plan_pairs_v60 import PLAN
from training.real_sources_v31 import SemanticParser
from training.teacher_v60 import evaluate


def open_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def tile(image):
    canvas = Image.new("RGB", (300, 145), "#181b21")
    fit = ImageOps.contain(image, canvas.size, Image.Resampling.LANCZOS)
    canvas.paste(fit, ((canvas.width-fit.width)//2, (canvas.height-fit.height)//2),
                 fit.getchannel("A") if "A" in fit.getbands() else None)
    return canvas


def sheets(output, rows, visuals):
    columns = ("Person input", "Assigned garment", "Re-composited Teacher")
    for first in range(0, len(rows), 8):
        canvas = Image.new("RGB", (900, 27+170*len(rows[first:first+8])), "#181b21")
        draw = ImageDraw.Draw(canvas)
        for j, value in enumerate(columns):
            draw.text((j*300+8, 6), value, fill="white")
        for j, (row, frames) in enumerate(zip(rows[first:first+8], visuals[first:first+8], strict=True)):
            y = 27+j*170
            for index, frame in enumerate(frames):
                canvas.paste(tile(frame), (index*300, y))
            failure = ", ".join(row["rejections"]) or "geometric QC pass"
            lp = row["qc"].get("garment_lpips")
            de = row["qc"].get("garment_delta_e")
            fidelity = f"LPIPS {lp:.3f}, ΔE {de:.1f}" if lp is not None else "fidelity unavailable"
            draw.text((8, y+148), f'{first+j:02d} {row["garment_category"]} | {failure} | {fidelity}', fill="white")
        canvas.save(output/f"review-{first//8:02d}.jpg", quality=91)


@torch.inference_mode()
def audit(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    started = perf_counter()
    archive = args.archive
    source = args.source
    _, pose, _ = upstream(str(source))
    # Only pose estimation and raster preparation run locally. FASHN weights
    # are never loaded and there is no diffusion or new trainable label.
    prep = FashnV15.__new__(FashnV15)
    prep.shape = NATIVE
    prep.draw_pose = pose.draw_pose
    prep.detector = pose.DWposeDetector(checkpoints_dir=str(args.pose_weights), device="cpu")
    parser, perceptual = SemanticParser(), lpips.LPIPS(net="alex").eval()
    population = {entry["sample_id"]: entry for entry in read_lines(archive / PLAN)}
    files = sorted((archive/"evaluations/calibration_raw").glob("*.png"))
    output = args.output or archive / "evaluations/offline-calibration"
    output.mkdir(parents=True, exist_ok=True)
    measures, visuals, reasons = [], [], Counter()
    for index, path in enumerate(files):
        row = population[path.stem]
        person = args.people / row["pair"]
        garment_path = args.garments / row["garment_path"]
        if sha256(person/"person.png") != row["input_sha256"] or sha256(garment_path) != row["garment_sha256"]:
            raise ValueError(f"V6.0 sample provenance mismatch {row['sample_id']}")
        original = open_rgb(person/"person.png")
        with Image.open(garment_path) as image:
            garment = image.convert("RGBA")
        landmarks = np.load(person/"pose33.npy", allow_pickle=False)
        case = prepare(np.asarray(original), parser, lambda _: landmarks, prep, source,
                       select_roi=visible_roi_v53, make_agnostic=apache2_clothing_agnostic_v53)
        generated = open_rgb(path)
        x, y, right, bottom = case["roi"]
        if generated.size != (right-x, bottom-y):
            raise ValueError(f"Raw Teacher ROI mismatch {path.name}")
        category = row["garment_category"] if args.shape_review else None
        changed, alpha, _, qc = evaluate(case, generated, parser, garment, perceptual, "cpu", category=category)
        rejected = quality_failures(qc, background_floor=35., retained_ceiling=.03) + qc["additional_rejections"]
        reasons.update(rejected)
        measures.append({"sample_id": row["sample_id"], "person_id": row["person_id"], "raw_sha256":sha256(path),
                         "garment_id":row["garment_id"], "garment_category":row["garment_category"],
                         "qc":qc, "rejections":rejected})
        if index%10==9:
            print(f"Local cached-pair audit {index+1}/{len(files)}", flush=True)
        visuals.append((original, garment, Image.fromarray(changed)))
    sheets(output, measures, visuals)
    valid = [row for row in measures if not row["rejections"]]
    candidate = {name:[float(np.quantile([row["qc"][name] for row in valid], q)) for q in (.5, .75, .9, .95)]
                 for name in ("garment_lpips", "garment_delta_e")} if valid else {}
    write_json(output/"metrics.json", {"cached_samples":len(measures),"numerical_prechecks_passed":len(valid),
               "prechecks_failed":len(measures)-len(valid),"rejection_counts":dict(reasons),"sample_quantiles":candidate,
               "quantiles":[.5,.75,.9,.95],"final_200_sample_calibration":False,"elapsed_seconds":perf_counter()-started,
               "cases":measures})
    print(json.dumps({"checked":len(measures),"passed_precheck":len(valid),"rejections":dict(reasons),"quantiles":candidate}),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=Path("artifacts_archive/v60"))
    p.add_argument("--people",type=Path,default=Path("artifacts_archive/v53"))
    p.add_argument("--garments",type=Path,default=Path("data/garments_v60"))
    p.add_argument("--pose-weights",type=Path,default=Path(".cache/v4-fashn-weights/dwpose"))
    p.add_argument("--source",type=Path,default=Path(".cache/fashn-src/src/fashn_vton"))
    p.add_argument("--output",type=Path)
    p.add_argument("--shape-review", action="store_true")
    audit(p.parse_args())
