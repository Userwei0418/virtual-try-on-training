"""Replay previously rendered keyframes to isolate the live DIS and Chrome costs."""
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import uvicorn

from engine.livemirror_engine import Keyframe, KeyframeRenderer, edit_matte, small_gray
from engine.realtime_v30 import GARMENT, MAX_BYTES, create_service


root = Path('artifacts_archive/v40/evaluations')
recorded = cv2.VideoCapture(str(root / 'milestone1_preflight/lora_final_selected_motion/comparison.mp4'))
frames = []
while True:
    ok, image = recorded.read()
    if not ok:
        break
    frames.append(np.ascontiguousarray(cv2.cvtColor(image[180:540, :, :], cv2.COLOR_BGR2RGB)))
recorded.release()
if len(frames) != 90:
    raise ValueError('Tracking control needs all 90 previously evaluated motion frames')
thumbs = np.stack([cv2.resize(frame[:, :640], (80, 45), interpolation=cv2.INTER_AREA).astype(np.int16)
                   for frame in frames])


class ReplayedKeyframes(KeyframeRenderer):
    def make(self, rgb, parse, points, seed, sequence):
        start = perf_counter()
        h, w = rgb.shape[:2]
        sample = cv2.resize(rgb, (80, 45), interpolation=cv2.INTER_AREA).astype(np.int16)
        index = np.abs(thumbs - sample).mean((1, 2, 3)).argmin()
        changed = cv2.resize(frames[index][:, 640:], (w, h), interpolation=cv2.INTER_AREA)
        alpha = edit_matte(rgb, changed, parse, parse)
        layer = changed.astype(np.float32) * (alpha[..., None] / 255)
        return Keyframe(small_gray(rgb), layer, alpha, sequence, (perf_counter() - start) * 1000, perf_counter())


cache = Path('.cache')
adapter = Path('artifacts_archive/v40/training_logs/milestone1/lora/snapshot-0033/checkpoints/fashn_v15_fast_lora.safetensors')
renderer = ReplayedKeyframes(cache / 'v4-fashn-weights', adapter, str(cache / 'fashn-src/src/fashn_vton'), GARMENT)
server = create_service(cache / 'v31-pretrained-assembly-only.safetensors', origins={'http://127.0.0.1:8774'},
                        keyframe_renderer=renderer, raft_scale=.5, synthesis_scale=.5)
uvicorn.run(server, host='127.0.0.1', port=8772, ws='websockets-sansio', ws_max_size=MAX_BYTES,
            ws_max_queue=2, ws_per_message_deflate=False)
