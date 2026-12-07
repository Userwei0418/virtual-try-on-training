from pathlib import Path
import json
import shutil

import cv2
import numpy as np
from PIL import Image
import torch

from training.agnostic_v53 import apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import sha256, write_json
from training.evaluate_agnostic_v52 import make_sheet, prepare
from training.evaluate_agnostic_v53 import GATE, SAMPLES, compose, quality_failures
from training.fashn_v15 import FashnV15, NATIVE, upstream
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import PoseReader

cv2.setNumThreads(1)
torch.set_num_threads(2)
base = Path("artifacts_archive/v53-refit")
output = Path("artifacts_archive/v53-taper")
report = json.loads((base / GATE).read_text())
source = Path("source/src/fashn_vton")
_, pose, _ = upstream(str(source))
runtime = FashnV15.__new__(FashnV15)
runtime.shape = NATIVE
runtime.detector = pose.DWposeDetector(checkpoints_dir="weights/dwpose", device="cuda:0")
runtime.draw_pose = pose.draw_pose
parser, pose_reader = SemanticParser(), PoseReader()
shutil.copytree(base / "evaluations", output / "evaluations", dirs_exist_ok=True)
cases = []
for row in report["cases"]:
    src = base / row["input"]
    assert sha256(src) == row["sha256"]
    with Image.open(src) as image:
        case = prepare(np.asarray(image.convert("RGB")), parser, pose_reader, runtime, source,
                       select_roi=visible_roi_v53, make_agnostic=apache2_clothing_agnostic_v53)
    assert list(case["roi"]) == row["roi"] and list(case["active_box"]) == row["active_box"]
    cases.append(case)
    directory = output / "evaluations" / SAMPLES / row["id"]
    raw = directory / "teacher-raw-roi.png"
    with Image.open(raw) as image:
        generated, alpha, erased, stats = compose(case, image.convert("RGB"), parser)
    with Image.open(directory / "final-mask.png") as image:
        assert np.array_equal(erased, np.asarray(image) > 127), row["id"]
    before = row["teacher"]
    for field in ("inference_ms", "batch_size", "decode_inclusive_ms"):
        stats[field] = before[field]
    assert abs(stats["raw_background_psnr_db"] - before["raw_background_psnr_db"]) < 1e-6
    stats["raw_roi_sha256"] = sha256(raw)
    row["teacher"] = stats
    row["teacher_gate_failures"] = quality_failures(stats, background_floor=38, retained_ceiling=.035)
    Image.fromarray(generated).save(directory / "teacher.png")
    Image.fromarray(np.rint(alpha * 255).astype(np.uint8)).save(directory / "teacher-alpha.png")
    print(row["id"], stats["raw_background_psnr_db"], row["teacher_gate_failures"], flush=True)
report["all_six_zero_black_wedges"] = all(r["teacher"]["top_black_wedge_pixels"] == 0 for r in report["cases"])
report["automatic_gate_passed"] = report["all_six_zero_black_wedges"] and all(
    not r["teacher_gate_failures"] for r in report["cases"] if r["pose_valid_for_gate"])
report["notes_on_recomposition"] = "Tapered color confidence; all six frozen Teacher raw arrays re-used, saved LoRA render and timings retained from the full T4 refit."
make_sheet(output, cases, report["cases"], lora_steps=3, samples=SAMPLES, name="v531-ab-overview.jpg")
write_json(output / GATE, report)
