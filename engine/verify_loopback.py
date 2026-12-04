"""Drive the local wire protocol at 30 input frames/s using an offline clip."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from websockets.asyncio.client import connect

from engine.evaluate_student import prepare
from engine.realtime_server import FRAME_BYTES, REQUEST, RESPONSE
from training.archive import write_json
from training.teacher_factory import PoseReader


def packets(source):
    detect = PoseReader()
    result = []
    for path in sorted(source.glob("*.jpg")):
        with Image.open(path) as image:
            frame = prepare(image, detect)
        result.append(frame.pose.astype("<f4").tobytes() + frame.crop.tobytes())
    if len(result) != 90:
        raise ValueError("90 frames required")
    return result


async def measure(frames, address):
    applied = []
    sent = 0
    start = perf_counter()
    slots = asyncio.Semaphore(2)
    finished = asyncio.Event()
    async with connect(address, origin="http://127.0.0.1:8768",
                       compression=None, max_size=FRAME_BYTES+1024) as ws:
        async def receive():
            while True:
                try:
                    packet = await asyncio.wait_for(ws.recv(),.35)
                except TimeoutError:
                    if finished.is_set() and len(applied) == sent:
                        return
                    continue
                sequence, when, model, server = RESPONSE.unpack_from(packet)
                if len(packet) != FRAME_BYTES+RESPONSE.size or (applied and sequence <= applied[-1]["sequence"]):
                    raise ValueError("Invalid frame response")
                received = perf_counter()
                applied.append({"sequence":sequence,"roundtrip_ms":(received-when)*1000,
                                "model_ms":model,"server_ms":server,"receive_ts":received})
                slots.release()

        consumer = asyncio.create_task(receive())
        try:
            for sequence, content in enumerate(frames,1):
                at = start + sequence / 30
                await asyncio.sleep(max(0,at-perf_counter()))
                if slots.locked():
                    continue
                await slots.acquire()
                await ws.send(REQUEST.pack(sequence,perf_counter())+content)
                sent += 1
            finished.set()
            await asyncio.wait_for(consumer,3)
        finally:
            if not consumer.done():
                consumer.cancel()
                await asyncio.gather(consumer,return_exceptions=True)
    stable = applied[10:]
    if len(stable) < 2:
        raise RuntimeError("Too few completed frames")
    log = {label:{key:float(np.percentile([event[label] for event in stable],pct))
                  for key,pct in (("p50",50),("p95",95))}
           for label in ("roundtrip_ms","server_ms","model_ms")}
    return {"input_frames":len(frames),"displayable_results":len(applied),
            "paced_frame_rate":30,"steady_result_fps":(len(stable)-1)/(stable[-1]["receive_ts"]-stable[0]["receive_ts"]),
            "mode":"untrained_api_pacing_only",**log}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--url",default="ws://127.0.0.1:8770/ws")
    args=parser.parse_args()
    metrics=asyncio.run(measure(packets(args.source),args.url))
    write_json(args.output,metrics)
    print(metrics)
