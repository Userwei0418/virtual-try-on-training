"""Generate bounded, independently verifiable V3.1 Teacher shards on Kaggle T4x2."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from time import perf_counter
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image
import torch

from training.archive import sha256, write_json
from training.fashn_v15 import BASE_SHA256, FashnV15, pack_noise, upstream
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import PoseReader, REVISION
from training.teacher_v31 import fetch_candidate, record_teacher_pair

BATCH = 4
STEPS = 20
REPOSITORY = "https://github.com/fashn-AI/fashn-vton-1.5.git"
MEDIAPIPE_ASSETS = {
    "pose_landmarker_lite.task": (
        "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    ),
    "selfie_multiclass_256x256.tflite": (
        "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
    ),
}
DWPOSE_ASSETS = {
    "yolox_l.onnx": "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
    "dw-ll_ucoco_384.onnx": "724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843",
}


def check(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Unexpected checkpoint hash: {path.name}")


def setup_assets(work):
    from huggingface_hub import hf_hub_download

    code = work / "source"
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    subprocess.run(["git", "-C", str(code), "fetch", "--depth", "1", REPOSITORY, REVISION], check=True)
    subprocess.run(["git", "-C", str(code), "checkout", "-q", "FETCH_HEAD"], check=True)
    revision = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError("Wrong FASHN source revision")
    weights = work / "weights"
    check(Path(hf_hub_download(repo_id="fashn-ai/fashn-vton-1.5", filename="model.safetensors", local_dir=weights)),
          BASE_SHA256)
    for name, expected in DWPOSE_ASSETS.items():
        check(Path(hf_hub_download(repo_id="fashn-ai/DWPose", filename=name, local_dir=weights / "dwpose")), expected)
    assets = work / "dist/assets"
    assets.mkdir(parents=True, exist_ok=True)
    for name, (suffix, expected) in MEDIAPIPE_ASSETS.items():
        path = assets / name
        with urlopen("https://storage.googleapis.com/mediapipe-models/" + suffix, timeout=90) as response, path.open("wb") as out:
            shutil.copyfileobj(response, out)
        check(path, expected)
    return weights, code / "src/fashn_vton"


class T4Labeler:
    def __init__(self, index, weights, source, garment, *, label_backend="kaggle_t4_fp16"):
        torch.cuda.set_device(index)
        self.index = index
        self.label_backend = label_backend
        _, poses, _ = upstream(str(source))
        detector = poses.DWposeDetector(checkpoints_dir=str(weights / "dwpose"), device="cpu")
        self.model = FashnV15(weights, garment, f"cuda:{index}", source=str(source), detector=detector,
                               dtype=torch.float16)
        self.poses = PoseReader()
        self.parser = SemanticParser()

    @torch.inference_mode()
    def process(self, rows, decoded, archive):
        torch.cuda.set_device(self.index)
        real = [(row, person) for row, (person, _) in zip(rows, decoded, strict=True) if person is not None]
        records = {row["sample_id"]: dict(row, accepted=False, stage="source_rehydration", qc_reasons=[reason],
                                           label_backend=self.label_backend)
                   for row, (person, reason) in zip(rows, decoded, strict=True) if person is None}
        if not real:
            return [records[row["sample_id"]] for row in rows], None
        batch = real + [real[-1]] * (BATCH - len(real))
        people = [person for _, person in batch]
        seeds = [int(row["input_sha256"][:16], 16) % (2**63 - 1) for row, _ in batch]
        torch.cuda.reset_peak_memory_stats(self.index)
        start = perf_counter()
        pixels, condition, boxes = self.model.condition_pixels(people)
        value = self.model.euler(pack_noise(seeds, self.model.shape, self.model.device, self.model.dtype),
                                 self.model.tensor(pixels), self.model.tensor(condition), STEPS, guidance=1.5)
        if not torch.isfinite(value).all().item():
            raise FloatingPointError(f"Nonfinite output on T4 {self.index}")
        images = self.model.images(value, boxes, [person.shape[:2] for person in people])
        metrics = {"gpu": self.index, "batch": BATCH, "real": len(real), "seconds": perf_counter() - start,
                   "allocated_mib": torch.cuda.max_memory_allocated(self.index) / 2**20,
                   "reserved_mib": torch.cuda.max_memory_reserved(self.index) / 2**20}
        for i, (row, person) in enumerate(real):
            record = record_teacher_pair(archive, row, person, images[i], condition[i], self.poses, self.parser, seeds[i], STEPS)
            records[row["sample_id"]] = dict(record, teacher_precision="fp16", label_backend=self.label_backend,
                                               teacher_pose_provider="CPUExecutionProvider")
        return [records[row["sample_id"]] for row in rows], metrics


def seal(output, scratch, entries, first, last, timing, *, allow_empty=False):
    import zstandard

    files = sorted(path for path in scratch.rglob("*") if path.is_file())
    if not files and not allow_empty:
        raise RuntimeError("No source could be rehydrated for this group")
    stem = f"v31_real_labels_{last:05d}"
    bundle = output / f"{stem}.tar.zst"
    temporary = bundle.with_suffix(".tmp")
    with temporary.open("wb") as blob, zstandard.ZstdCompressor(level=4).stream_writer(blob) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as packed:
            for path in files:
                packed.add(path, arcname=path.relative_to(scratch).as_posix(), recursive=False)
    temporary.replace(bundle)
    write_json(output / f"{stem}.json", {"start": first, "end": last, "bundle": bundle.name,
               "sha256": sha256(bundle), "members": {path.relative_to(scratch).as_posix(): sha256(path) for path in files},
               "rows": entries, "timing": timing})
    if scratch.is_dir():
        shutil.rmtree(scratch)
    return stem


def run(job, garment, work=Path("/tmp/pfwarp-t4-stage1"), output=Path("/kaggle/working")):
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError("This job requires the free Kaggle T4x2 accelerator")
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    weights, source = setup_assets(work)
    rows = job["rows"]
    history = []
    total_start = perf_counter()
    environment = {"job_sha256": job["job_sha256"], "shards": history, "precision": "fp16",
                   "hardware": [torch.cuda.get_device_name(i) for i in range(2)], "torch": str(torch.__version__),
                   "cuda": torch.version.cuda}
    with ThreadPoolExecutor(max_workers=2) as gpu, ThreadPoolExecutor(max_workers=8) as download:
        initial = [gpu.submit(T4Labeler, i, weights, source, garment) for i in range(2)]
        labelers = [future.result() for future in initial]
        for offset in range(0, len(rows), BATCH * 2):
            scratch = work / "shard"
            candidates = rows[offset:offset + BATCH * 2]
            decoded = list(download.map(fetch_candidate, candidates))
            starts = [gpu.submit(labelers[i].process, candidates[i * BATCH:(i+1) * BATCH],
                                 decoded[i * BATCH:(i+1) * BATCH], scratch)
                      for i in range((len(candidates) + BATCH - 1) // BATCH)]
            result = [future.result() for future in starts]
            records = [row for group, _ in result for row in group]
            start = job["start"] + offset
            end = start + len(records) - 1
            history.append(seal(output, scratch, records, start, end, [timing for _, timing in result if timing]))
            write_json(output / "run.json", dict(environment, elapsed_seconds=perf_counter() - total_start,
                                                complete=offset + len(records) == len(rows)))
            print(f"Stage 1 step {end}/{job['total']} · {sum(row['accepted'] for row in records)}/{len(records)} QC pass", flush=True)
