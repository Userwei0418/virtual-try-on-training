import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from training.agnostic_v53 import apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import sha256, write_json
from training.evaluate_agnostic_v52 import prepare
from training.fashn_v15 import FashnV15, NATIVE, upstream
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import PoseReader

archive = Path("artifacts_archive/v53")
source = Path(".cache/fashn-src/src/fashn_vton")
cv2.setNumThreads(1)
torch.set_num_threads(1)
runtime = FashnV15.__new__(FashnV15)
_, pose, _ = upstream(str(source))
runtime.shape = NATIVE
runtime.detector = pose.DWposeDetector(checkpoints_dir=".cache/v4-fashn-weights/dwpose", device="cpu")
runtime.draw_pose = pose.draw_pose
parser, poses = SemanticParser(), PoseReader()
results = []
for row in json.loads((archive / "datasets/ab_inputs.json").read_text()):
    path = archive / row["input"]
    assert sha256(path) == row["sha256"]
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    case = prepare(rgb, parser, poses, runtime, source, select_roi=visible_roi_v53, make_agnostic=apache2_clothing_agnostic_v53)
    x0, y0, x1, y1 = case["roi"]
    erased = np.zeros(rgb.shape[:2], dtype=bool)
    erased[y0:y1, x0:x1] = case["mask"]
    with Image.open(archive / "evaluations/samples" / row["id"] / "final-mask.png") as previous:
        old = np.asarray(previous) > 127
    maps = case["old_maps"]
    clear_background = (maps[..., 0] >= .60) & (maps[..., 4] < .18)
    bottom_cloth = (maps[..., 4] >= .35)
    bottom_cloth[:round(.75 * len(bottom_cloth))] = False
    stats = {"id": row["id"], "before_top_24_clear_bg_erased": int((clear_background[:24] & old[:24]).sum()),
             "after_top_24_clear_bg_erased": int((clear_background[:24] & erased[:24]).sum()),
             "before_lower_clothes_erased": int((bottom_cloth & old).sum()),
             "after_lower_clothes_erased": int((bottom_cloth & erased).sum()),
             "lower_clothes_pixels": int(bottom_cloth.sum()),
             "strict_identity_erased": int((case["identity"] & case["mask"]).sum())}
    assert not stats["after_top_24_clear_bg_erased"] and not stats["strict_identity_erased"]
    print(json.dumps(stats), flush=True)
    results.append(stats)
write_json(archive / "evaluations/v531-conditioning-preflight.json", {
    "test_type": "CPU mask preflight on six original images; no Teacher inference", "cases": results})
