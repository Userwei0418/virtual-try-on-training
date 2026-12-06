"""Label a reserved Stage 1 range on one Colab T4 with the verified FP16 Teacher."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

BACKEND = "colab_t4_fp16"


def label_range(work):
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="1")
    requirements = {
        "mediapipe": "mediapipe", "onnxruntime": "onnxruntime", "einops": "einops",
        "safetensors": "safetensors", "huggingface_hub": "huggingface-hub", "zstandard": "zstandard",
    }
    missing = [package for name, package in requirements.items() if importlib.util.find_spec(name) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

    import cv2
    from PIL import Image
    import torch

    from training.archive import write_json
    from training.kaggle_teacher_v31 import BATCH, T4Labeler, seal, setup_assets
    from training.teacher_v31 import fetch_candidate

    job = json.loads((work / "job.json").read_text())
    digest = job.pop("job_sha256")
    if hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest() != digest:
        raise ValueError("Colab job does not match its reservation hash")
    rows = job["rows"]
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("The Colab reservation must contain distinct candidates")
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This job requires a single Colab T4")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    probe = torch.ones((8, 8), device="cuda", dtype=torch.float16)
    if (probe @ probe)[0, 0].item() != 8:
        raise RuntimeError("FP16 CUDA smoke test failed")
    print(f"FP16 verified on {torch.cuda.get_device_name(0)}. Preparing pinned Teacher.", flush=True)

    os.chdir(work)
    weights, source = setup_assets(work)
    with Image.open(work / "garment.png") as asset:
        rgba = asset.convert("RGBA")
        garment = Image.new("RGB", rgba.size, "white")
        garment.paste(rgba, mask=rgba.getchannel("A"))
    labeler = T4Labeler(0, weights, source, garment, label_backend=BACKEND)
    output = work / "results"
    output.mkdir(exist_ok=True)
    started = perf_counter()
    environment = {"job_sha256": digest, "backend": BACKEND, "precision": "fp16", "batch_size": BATCH,
                   "hardware": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "cuda": torch.version.cuda}
    write_json(output / "environment.json", environment)
    with ThreadPoolExecutor(max_workers=4) as downloads:
        for offset in range(0, len(rows), BATCH):
            candidates = rows[offset:offset + BATCH]
            start = job["start"] + offset
            end = start + len(candidates) - 1
            decoded = list(downloads.map(fetch_candidate, candidates))
            scratch = work / "current-batch"
            entries, timing = labeler.process(candidates, decoded, scratch)
            seal(output, scratch, entries, start, end, [timing] if timing else [], allow_empty=True)
            print(f"Stage 1 step {end}/{job['total']} · {sum(row['accepted'] for row in entries)}/{len(entries)} QC pass", flush=True)
    write_json(output / "complete.json", dict(environment, count=len(rows), seconds=perf_counter() - started))


if __name__ == "__main__":
    label_range(Path(sys.argv[1]).resolve())
