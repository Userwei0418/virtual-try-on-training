"""Use the actual M5 fallback service with the remote keyframe URL disconnected."""
import asyncio
import json
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter, sleep
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np
from websockets.asyncio.client import connect

from engine.evaluate_v40 import model_inputs
from engine.realtime_v30 import LIVEMIRROR_PROTO, MAGIC, PARSE_SHAPES, PATCH_BOUNDS, REQUEST, RESPONSE
from training.archive import write_json
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import PoseReader

OUT = Path("artifacts_archive/v40/evaluations/v41")
CACHE = Path(".cache/v41")
PORT = 8777


async def frames(rgb, points, parse):
    h, w = rgb.shape[:2]
    ph, pw = PARSE_SHAPES[w, h]
    normalized = np.stack([cv2.resize(layer, (pw, ph)) for layer in parse])
    maps = np.rint(np.clip(normalized, 0, 1) * 255).astype(np.uint8)
    data = points.astype("<f4").tobytes() + rgb.tobytes() + maps.tobytes()
    alpha = []
    blank = 0
    started = perf_counter()
    async with connect(f"ws://127.0.0.1:{PORT}/ws", origin="http://127.0.0.1:8768",
                       subprotocols=[LIVEMIRROR_PROTO], max_size=2 << 20) as live:
        for serial in range(1, 3000):
            await live.send(REQUEST.pack(MAGIC, 4, 1, w, h, serial, perf_counter()) + data)
            reply = await asyncio.wait_for(live.recv(), timeout=3)
            _, version, method, rw, rh, frame, *_ = RESPONSE.unpack_from(reply)
            if (version, rw, rh, frame) != (4, w, h, serial):
                raise ValueError("Unexpected streaming reply")
            raw = reply[RESPONSE.size:]
            if method == 3:
                if raw != PATCH_BOUNDS.pack(0, 0, 0, 0):
                    raise ValueError("Initial camera frame did not get a transparent patch")
                blank += 1
            elif method == 1:
                payload = raw if len(raw) == w * h * 4 else raw[PATCH_BOUNDS.size:]
                alpha.append(int(max(payload[3::4], default=0)))
                if len(alpha) == 5:
                    break
            else:
                raise ValueError("Standalone stream did not use FASHN")
            if perf_counter() - started > 95:
                raise TimeoutError("No M5 keyframe arrived in 95 seconds")
            await asyncio.sleep(.04)
    if not blank or len(alpha) != 5 or any(a >= b for a, b in zip(alpha, alpha[1:])):
        raise ValueError(f"Stand-alone fade did not ramp through five frames: {alpha}")
    with urlopen(f"http://127.0.0.1:{PORT}/health", timeout=4) as response:
        health = json.load(response)
    if health["keyframe_backend"] != "mps" or health["student_sha256"] is not None:
        raise ValueError("The disconnected worker test used an unexpected inference backend")
    return {"transparent_frames_waiting": blank, "alpha_max_each_of_five_frames": alpha,
            "elapsed_seconds": perf_counter() - started, "same_websocket": True, "health": health}


def main():
    if not (OUT / "chrome_720p.json").is_file():
        raise FileNotFoundError("Run the Chrome gauge before the local M5 fallback test")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        unavailable = probe.getsockname()[1]
    with (CACHE / "fallback-engine.log").open("w") as log:
        server = subprocess.Popen([sys.executable, "-m", "engine.realtime_v30", "--port", str(PORT),
            "--livemirror-standalone", "--remote-gpu-url", f"http://127.0.0.1:{unavailable}/keyframe",
            "--lora", "artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(30):
                try:
                    with urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    sleep(1)
            else:
                raise TimeoutError("The isolated fallback server did not start")
            camera = Path("artifacts_archive/v40/evaluations/live_closeup_gate/normal_indoor_shirt.jpg")
            _, rgb, points, masks = model_inputs(camera, PoseReader(), SemanticParser())
            receipt = asyncio.run(frames(rgb, points, masks))
            write_json(OUT / "local_fallback_smoke.json", receipt)
            print(json.dumps(receipt, ensure_ascii=False), flush=True)
        finally:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    main()
