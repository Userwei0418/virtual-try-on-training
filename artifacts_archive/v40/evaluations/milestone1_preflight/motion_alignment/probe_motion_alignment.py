"""Measure whether adjacent-frame DIS helps the frozen V4 720p motion clip."""
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from engine.evaluate_v40 import composite, render_sheet
from engine.livemirror_engine import (
    FLOW_SIZE, KeyframeRenderer, LiveMirror, face_keepout, map_coordinates,
    semantic_pose, sized_maps, small_gray,
)
from engine.realtime_server import GARMENT
from prepare_release_candidate import current_snapshot, run
from training.archive import sha256, write_json
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import PoseReader
from training.teacher_v30 import restore_pose


class AdjacentFlow:
    """Compare the anchor and chained mappings, sampling the garment only once."""

    def __init__(self, key):
        self.direct = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.adjacent = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.alpha = cv2.resize(key.alpha, FLOW_SIZE, interpolation=cv2.INTER_AREA)
        self.previous_gray = self.previous_map = None
        self.details = []

    def error(self, incoming, anchor, displacement):
        xx, yy = map_coordinates(*FLOW_SIZE)
        x, y = xx + displacement[..., 0], yy + displacement[..., 1]
        warped = cv2.remap(anchor, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        support = cv2.remap(self.alpha, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return cv2.absdiff(incoming, warped), support

    def calc(self, incoming, anchor, unused):
        direct = self.direct.calc(incoming, anchor, None)
        chain, use = direct, False
        error_direct, alpha_direct = self.error(incoming, anchor, direct)
        support = cv2.compare(alpha_direct, .35, cv2.CMP_GT)
        direct_score = cv2.mean(error_direct, mask=support)[0]
        chain_score = None
        if self.previous_gray is not None:
            incremental = self.adjacent.calc(incoming, self.previous_gray, None)
            xx, yy = map_coordinates(*FLOW_SIZE)
            chain = incremental + cv2.remap(self.previous_map, xx + incremental[..., 0],
                                          yy + incremental[..., 1], cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REPLICATE)
            error_chain, alpha_chain = self.error(incoming, anchor, chain)
            common = cv2.compare(cv2.min(alpha_direct, alpha_chain), .35, cv2.CMP_GT)
            direct_common = cv2.mean(error_direct, mask=common)[0]
            chain_score = cv2.mean(error_chain, mask=common)[0]
            area = cv2.countNonZero(support)
            use = area > 0 and cv2.countNonZero(common) > .90 * area and chain_score + .45 < direct_common
        selected = chain if use else direct
        self.details.append({"direct_residual": direct_score, "chain_common_residual": chain_score,
                             "selected_chain": use})
        self.previous_gray, self.previous_map = incoming, selected
        return selected


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    path = Path("artifacts_archive/v40/evaluations/live_closeup_gate/raise_forearms_720p.mp4")
    out = Path(".cache/v40-milestone1/motion_alignment")
    out.mkdir(exist_ok=True)
    source = cv2.VideoCapture(str(path))
    adapter = current_snapshot(run / "lora", "lora") / "checkpoints/fashn_v15_fast_lora.safetensors"
    worker = KeyframeRenderer(Path(".cache/v4-fashn-weights"), adapter,
                              ".cache/fashn-src/src/fashn_vton", GARMENT)
    parse, pose = SemanticParser(), PoseReader()
    seed = 0x45AA4433
    mirrors = [LiveMirror(worker, seed), LiveMirror(worker, seed)]
    rows, sheet = [], []
    try:
        for index in range(90):
            available, bgr = source.read()
            if not available or bgr.shape != (720, 1280, 3):
                raise ValueError(f"Invalid input frame {index}")
            original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(original, (576, 320), interpolation=cv2.INTER_AREA)
            semantic = parse(rgb)
            points = restore_pose(rgb, pose)
            if points is None or points[11:13, 3].min() < .35:
                points = semantic_pose(semantic)
            if points is None:
                raise ValueError(f"Pose unavailable on frame {index}")
            if index == 0:
                key = worker.make(rgb, semantic, points, seed, index)
                for mirror in mirrors:
                    mirror.current = key
                mirrors[1].flow = AdjacentFlow(key)
            outputs, timings = [], []
            gray = small_gray(rgb)
            for mirror in mirrors:
                start = perf_counter()
                pixels, _ = mirror.render(rgb, semantic, points, gray=gray)
                timings.append((perf_counter() - start) * 1000)
                outputs.append(np.frombuffer(pixels, np.uint8).reshape(320, 576, 4))
            face = face_keepout(sized_maps(semantic, (576, 320))) == 1
            rows.append({"frame": index + 1, "face_alpha_max": [int(a[..., 3][face].max()) for a in outputs],
                         "render_ms": timings, **mirrors[1].flow.details[-1]})
            if index in {0, 14, 29, 44, 59, 70, 79, 89}:
                original_image = Image.fromarray(original)
                sheet.append((f"Frame {index + 1}", [original_image, *(composite(original_image, a) for a in outputs)]))
    finally:
        source.release()
    render_sheet(sheet, out / "alignment_comparison.jpg", ("Input", "Current direct DIS", "Selected adjacent mapping"))
    times = np.array([row["render_ms"] for row in rows])
    receipt = {"scope": "90 consecutive 720p real frames, shared native Fast-LoRA keyframe, sequential replay",
               "input_sha256": sha256(path), "adapter_sha256": sha256(adapter),
               "frames": rows, "p50_ms": np.percentile(times, 50, axis=0).tolist(),
               "p95_ms": np.percentile(times, 95, axis=0).tolist(),
               "adjacent_selected_frames": sum(row["selected_chain"] for row in rows)}
    write_json(out / "alignment_metrics.json", receipt)
    print({k: v for k, v in receipt.items() if k != "frames"}, flush=True)


if __name__ == "__main__":
    main()
