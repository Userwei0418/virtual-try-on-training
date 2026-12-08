"""Remote portion of the V6 continuation, invoked only by the authorized launcher."""

import argparse
from hashlib import sha256 as digest
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from training.archive import append_record, read_lines, sha256, write_json
from training.resume_v60_inputs import GARMENTS, PLAN, V53, V60, write_jsonl


CALIBRATION = Path("evaluations/teacher-fidelity-calibration.json")
LEDGER = Path("datasets/teacher-labels.jsonl")
ADAPTER = Path("checkpoints/fashn_v15_fast_lora_v60.safetensors")
HOLDOUT = Path("evaluations/holdout-matrix-summary.json")


def run_module(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def verify_ledger(root, path, rows, profile):
    from training.archive_v53 import ALLOWED, forbidden

    records = {}
    seen = set()
    repaired = False
    for record in read_lines(path):
        identifier = record["sample_id"]
        source = rows.get(identifier)
        if source is None or identifier in seen or record.get("pad_mode") != profile:
            raise ValueError(f"Unexpected committed Teacher sample {identifier}")
        seen.add(identifier)
        if any(record[name] != source[name] for name in ("input_sha256", "garment_sha256", "seed", "split")):
            raise ValueError(f"Teacher sample changed for {identifier}")
        pair = Path(record["pair"])
        if pair.parent.as_posix() not in ("datasets/v60_teacher_pairs", "rejected_qc/v60") or pair.name != identifier or forbidden(pair):
            raise ValueError("Unapproved generated sample path")
        if not set(record["files"]).issubset(ALLOWED):
            raise ValueError("Unapproved generated sample files")
        damaged = []
        for file, checksum in record["files"].items():
            target = root / pair / file
            if not target.is_file() or target.is_symlink() or sha256(target) != checksum:
                damaged.append(file)
        if damaged:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            quarantine = root / "rejected_qc/obsolete" / f"{identifier}-{timestamp}"
            quarantine.parent.mkdir(parents=True, exist_ok=True)
            if (root / pair).exists():
                (root / pair).rename(quarantine)
            log = root / "training_logs/teacher-repairs.jsonl"
            log.parent.mkdir(parents=True, exist_ok=True)
            append_record(log, {"sample_id": identifier, "damaged_files": damaged, "prior_record": record,
                                "quarantine": str(quarantine.relative_to(root))})
            repaired = True
            continue
        records[identifier] = record
    if repaired:
        write_jsonl(path, records.values())
    return records


def merge_shards(profile, *, partial=False):
    rows = {row["sample_id"]: row for row in read_lines(V60 / PLAN)}
    parts = [verify_ledger(V60, V60 / f"datasets/teacher-labels-{index:02d}.jsonl", rows, profile) for index in (0, 1)]
    if set(parts[0]) & set(parts[1]):
        raise ValueError("Dual T4 assignments overlapped")
    prior = verify_ledger(V60, V60 / LEDGER, rows, profile)
    merged = parts[0] | parts[1]
    if any(prior[identifier] != merged[identifier] for identifier in prior.keys() & merged.keys()):
        raise ValueError("Provider histories disagree for the same Teacher sample")
    merged.update(prior)
    if partial or len(merged) == len(rows):
        write_jsonl(V60 / LEDGER, (merged[identifier] for identifier in rows if identifier in merged))
    return len(merged), len(rows)


def ensure_assets():
    from training.kaggle_teacher_v31 import setup_assets

    return setup_assets(Path.cwd())


def report(stage, receipt, **extra):
    write_json(V60 / "training_logs/resume-worker.json", {
        "stage": stage, "plan_sha256": receipt["plan_sha256"],
        "decision_sha256": digest(json.dumps(receipt["decision"], sort_keys=True).encode()).hexdigest(), **extra,
    })


def worker(window=None):
    receipt = json.loads(Path("resume-inputs.json").read_text())
    if sha256(V60 / PLAN) != receipt["plan_sha256"]:
        raise ValueError("Remote pair plan differs from approved local staging")
    profile = receipt["decision"]["padding"]
    if profile not in ("zero", "white_replicate") or not receipt["decision"]["resume_ready"]:
        raise ValueError("An offline-verified preprocessing decision is required")
    weights, source = ensure_assets()
    common = ["--archive", V60, "--weights", weights, "--source", source, "--garments", GARMENTS]
    label = [*common, "--people", V53, "--pad-mode", profile]
    distill = [*common, "--pad-mode", profile, "--step1250", "step1250.safetensors"]
    final = [*common, "--people", V53, "--lora", V60 / ADAPTER]
    if window is None:
        rows = {row["sample_id"]: row for row in read_lines(V60 / PLAN)}
        if any((V60 / f"datasets/teacher-labels-{index:02d}.jsonl").is_file() for index in (0, 1)):
            merge_shards(profile, partial=True)
        previous = verify_ledger(V60, V60 / LEDGER, rows, profile)
        report("teacher", receipt, verified_existing_pairs=len(previous), total=len(rows))
        if not (V60 / ADAPTER).is_file():
            run_module("training.teacher_v60", *label)
            report("distill", receipt)
            run_module("training.distill_fashn_v60", *distill)
        report("holdout", receipt)
        run_module("training.evaluate_v60", *final)
        report("ready_for_local_phase7", receipt)
        return

    import torch

    if torch.cuda.device_count() != 2 or not all("T4" in torch.cuda.get_device_name(i) for i in (0, 1)):
        raise RuntimeError("The Kaggle route requires two verified CUDA T4 devices")
    label.append("--allow-cpu-pose")
    if not (V60 / CALIBRATION).is_file():
        run_module("training.teacher_v60", *label, "--calibrate-only", "--batch", 2)
        report("label_shards", receipt)
        return
    count, total = merge_shards(profile)
    if count < total:
        workers = [subprocess.Popen([sys.executable, "-u", "-m", "training.teacher_v60", *map(str, label),
                                     "--device", f"cuda:{index}", "--shards", "2", "--shard-index", str(index),
                                     "--batch", "2", "--max-pairs", str(window)]) for index in (0, 1)]
        try:
            codes = [job.wait() for job in workers]
        finally:
            for job in workers:
                if job.poll() is None:
                    job.terminate()
        if any(codes):
            raise RuntimeError(f"Dual T4 Teacher work failed: {codes}")
        count, total = merge_shards(profile)
        report("label_shards", receipt, verified_existing_pairs=count, total=total)
        return
    if not (V60 / ADAPTER).is_file():
        run_module("training.teacher_v60", *label)
        run_module("training.distill_fashn_v60", *distill, "--max-updates", max(25, window))
        report("distill", receipt)
    else:
        run_module("training.evaluate_v60", *final, "--max-pairs", window)
        report("ready_for_local_phase7" if (V60 / HOLDOUT).is_file() else "holdout", receipt)


def bootstrap():
    dependencies = ("cv2", "einops", "mediapipe", "onnxruntime", "lpips", "safetensors", "huggingface_hub", "skimage", "zstandard")
    distribution = {"cv2": "opencv-python-headless", "onnxruntime": "onnxruntime-gpu", "skimage": "scikit-image"}
    missing = [distribution.get(package, package) for package in dependencies if importlib.util.find_spec(package) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dual-t4-window", type=int)
    arguments = cli.parse_args()
    if arguments.dual_t4_window is not None and arguments.dual_t4_window < 1:
        cli.error("The pair limit must be positive")
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="1")
    bootstrap()
    worker(arguments.dual_t4_window)
