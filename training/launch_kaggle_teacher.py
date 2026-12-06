"""Run free Kaggle T4 Teacher batches and verify each segment before advancing the archive."""
import argparse
from base64 import b64encode
import fcntl
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from time import sleep
import zipfile

import cv2
import numpy as np
from PIL import Image
import zstandard

from training.archive import read_lines, sha256, verify, write_json
from training.archive_v30 import inventory_v30
from training.fashn_v15 import NATIVE, NOISE_VERSION, fit_canvas
from training.teacher_clothing_qc import excluded_pairs
from training.teacher_v31 import QC_APPROVED_TRAIN_TARGET, REVISION, teacher_candidates

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/kaggle-t4-stage1"
CLI = ROOT / ".cache/kaggle-t4-parity/kaggle_cli.py"
ARCHIVE = ROOT / "artifacts_archive/v30"
MANIFEST = ARCHIVE / "datasets/dataset_manifest_v31_real.jsonl"
GATE = ROOT / "artifacts_archive/v40/evaluations/kaggle_t4_batch4/gate.json"
OWNER = "zhouwei04"
FILES = (
    "archive", "archive_v30", "coordinates", "fashn_v15", "hardware", "kaggle_teacher_v31",
    "pose_and_losses", "real_sources_v31", "repo_sync", "source_pool", "teacher_clothing_qc",
    "teacher_factory", "teacher_v30", "teacher_v31",
)
BOOTSTRAP = """
import base64
import importlib.util
import io
import os
import sys
import zipfile
from pathlib import Path
import subprocess

os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
needed = ('mediapipe', 'onnxruntime', 'einops', 'safetensors', 'huggingface_hub', 'zstandard', 'matplotlib')
missing = [name for name in needed if importlib.util.find_spec(name) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
code = Path('/tmp/pfwarp-t4-program')
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PROJECT))) as archive:
    archive.extractall(code)
sys.path.insert(0, str(code))
from PIL import Image
from training.kaggle_teacher_v31 import run
with Image.open(io.BytesIO(base64.b64decode(GARMENT))) as img:
    run(JOB, img.convert('RGB'))
"""


def cli(*args):
    process = subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True, timeout=600)
    output = process.stdout + process.stderr
    if process.returncode:
        raise RuntimeError(output.strip())
    return output


def free_hours():
    text = cli("quota")
    found = re.search(r"^GPU\s+[\d.]+h\s+([\d.]+)h\s+", text, re.M)
    if not found:
        raise RuntimeError("Kaggle did not return a numeric free GPU quota")
    return float(found.group(1))


def qualified(rows):
    excluded = excluded_pairs(ARCHIVE)
    return len({row["original_sha256"] for row in rows if row.get("accepted") and row["split"] == "train"
                and row["sample_id"] not in excluded})


def pending_plan(size):
    processed = read_lines(MANIFEST)
    existing = {row["sample_id"] for row in processed}
    pool, _ = teacher_candidates(ARCHIVE)
    if len(existing) != len(processed):
        raise ValueError("Duplicate sample IDs in the active Teacher manifest")
    if qualified(processed) >= QC_APPROVED_TRAIN_TARGET:
        return None
    rows = [row for row in pool if row["sample_id"] not in existing][:size]
    if not rows:
        return None
    start = len(processed) + 1
    job = {"start": start, "total": len(pool), "base_sha256": sha256(MANIFEST), "rows": rows}
    job["job_sha256"] = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    return job


def make_kernel(job, directory, slug):
    with BytesIO() as source:
        with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED) as package:
            package.writestr("training/__init__.py", "")
            for module in FILES:
                path = f"training/{module}.py"
                package.write(ROOT / path, path)
        project = b64encode(source.getvalue()).decode()
    with Image.open(ROOT / "dist/assets/field-tee-photo.png") as raw:
        asset = raw.convert("RGBA")
        white = Image.new("RGB", asset.size, "white")
        white.paste(asset, mask=asset.getchannel("A"))
        canvas, _ = fit_canvas(np.asarray(white), NATIVE, border=cv2.BORDER_REFLECT_101)
    with BytesIO() as png:
        Image.fromarray(canvas).save(png, format="PNG", optimize=True)
        garment = b64encode(png.getvalue()).decode()
    body = f"PROJECT = {project!r}\nGARMENT = {garment!r}\nJOB = {job!r}\n" + BOOTSTRAP
    compile(body, "teacher.py", "exec")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "teacher.py").write_text(body)
    write_json(directory / "kernel-metadata.json", {
        "id": f"{OWNER}/{slug}", "title": slug.replace("-", " "), "code_file": "teacher.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    })


def verify_shard(directory, record, expected, start, *, label_backend="kaggle_t4_fp16"):
    rows = record["rows"]
    end = start + len(expected) - 1
    if not expected or record["start"] != start or record["end"] != end or len(rows) != len(expected):
        raise ValueError(f"Invalid range in Stage 1 output at {start}")
    bundle = directory / f"v31_real_labels_{end:05d}.tar.zst"
    if record["bundle"] != bundle.name or sha256(bundle) != record["sha256"]:
        raise ValueError(f"Incorrect package hash at {start}")
    members = record["members"]
    allowed = set()
    for source, row in zip(expected, rows, strict=True):
        for key in ("sample_id", "original_sha256", "split", "source_url", "license", "job_id"):
            if row[key] != source[key]:
                raise ValueError(f"Changed source provenance for {source['sample_id']}")
        if row.get("label_backend") != label_backend:
            raise ValueError("Wrong Teacher backend")
        if row.get("stage") == "source_rehydration":
            if row["accepted"] or not row.get("qc_reasons"):
                raise ValueError("Failed source was recorded as accepted")
            continue
        sample = source["sample_id"]
        pair = f"datasets/labeled_real_v31/{sample}"
        seed = int(source["input_sha256"][:16], 16) % (2**63 - 1)
        if (row["pair"] != pair or row.get("teacher_precision") != "fp16" or row["teacher_revision"] != REVISION
                or row["noise_version"] != NOISE_VERSION or row["seed"] != seed or row["guidance"] != 1.5
                or row["diffusion_steps"] != 20 or row["accepted"] != (not row["qc_reasons"])):
            raise ValueError(f"Changed Teacher configuration for {sample}")
        if row["original_candidate_sha256"] != source["input_sha256"]:
            raise ValueError(f"Changed source crop for {sample}")
        required = {"person.png": row["input_sha256"], "teacher.png": row["teacher_sha256"],
                    "fashn_pose.png": row["pose_condition_sha256"]}
        for name, digest in required.items():
            if members.get(f"{pair}/{name}") != digest:
                raise ValueError(f"Conflicting hash in {sample}/{name}")
        frame_files = {f"{pair}/{name}" for name in (*required, "parse6.npz")}
        masks = {f"{pair}/{name}" for name in ("pose33.npy", "fabric.png", "hull.png", "fg.png", "erase.png", "logo.png")}
        if not frame_files <= members.keys() or (row["accepted"] and not masks <= members.keys()):
            raise ValueError(f"Required label files missing for {sample}")
        allowed |= frame_files | masks
    if not set(members) <= allowed:
        raise ValueError("Unexpected paths in Kaggle output")
    seen = set()
    with bundle.open("rb") as stream, zstandard.ZstdDecompressor().stream_reader(stream) as raw:
        with tarfile.open(fileobj=raw, mode="r|") as tar:
            for entry in tar:
                if not entry.isfile() or entry.name not in members or entry.name in seen or entry.size > 16 * 2**20:
                    raise ValueError(f"Unexpected archive member: {entry.name}")
                if hashlib.sha256(tar.extractfile(entry).read()).hexdigest() != members[entry.name]:
                    raise ValueError(f"Wrong raw label hash: {entry.name}")
                seen.add(entry.name)
    if seen != members.keys():
        raise ValueError("A manifest member is missing from the package")
    return bundle


def finish_manifest(journal):
    current = json.loads(journal.read_text())
    digest = sha256(MANIFEST)
    if digest == current["previous"]:
        return
    if digest != current["next"]:
        raise ValueError("Pending Stage 1 transaction conflicts with the archive manifest")
    for name, expected in current["files"].items():
        if sha256(ARCHIVE / name) != expected:
            raise ValueError(f"Stage 1 transaction lost {name}")
    index = ARCHIVE / "MANIFEST.json"
    write_json(index, inventory_v30(ARCHIVE))
    verify(ARCHIVE, index)
    journal.unlink()


def ingest(directory, job, execution, *, allow_partial=False):
    run = json.loads((directory / "run.json").read_text())
    if run["job_sha256"] != job["job_sha256"] or run["precision"] != "fp16" or len(run["hardware"]) != 2:
        raise ValueError("Kaggle output is for a different job or GPU configuration")
    if any("T4" not in name for name in run["hardware"]) or sha256(MANIFEST) != job["base_sha256"]:
        raise ValueError("GPU validation or base-manifest check failed")
    start = job["start"]
    rows, bundles, receipts = [], [], []
    for name in run["shards"]:
        end = start + min(8, len(job["rows"]) - len(rows)) - 1
        if name != f"v31_real_labels_{end:05d}":
            raise ValueError("Kaggle shards are out of order")
        record = json.loads((directory / f"{name}.json").read_text())
        expected = job["rows"][len(rows):len(rows) + end - start + 1]
        bundles.append(verify_shard(directory, record, expected, start))
        receipts.append({k: record[k] for k in ("start", "end", "bundle", "sha256", "timing")})
        rows.extend(record["rows"])
        start = end + 1
    if not rows or (len(rows) != len(job["rows"]) and not allow_partial):
        raise ValueError("The Kaggle job did not complete the expected candidate range")
    files = {}
    for source in bundles:
        destination = ARCHIVE / "datasets" / source.name
        expected = sha256(source)
        if destination.exists():
            if sha256(destination) != expected:
                raise ValueError(f"Cannot replace existing shard {destination.name}")
        else:
            temporary = destination.with_suffix(".tmp")
            shutil.copyfile(source, temporary)
            if sha256(temporary) != expected:
                raise OSError("New local shard failed the copy hash")
            temporary.replace(destination)
        files[destination.relative_to(ARCHIVE).as_posix()] = expected
    logs = ARCHIVE / "training_logs/kaggle_t4"
    logs.mkdir(parents=True, exist_ok=True)
    receipt = logs / f"{job['start']:05d}-{start - 1:05d}.json"
    write_json(receipt, {"kaggle_job": execution, "platform": run, "shards": receipts,
                         "candidate_count": len(rows), "qc_pass": sum(row["accepted"] for row in rows)})
    files[receipt.relative_to(ARCHIVE).as_posix()] = sha256(receipt)
    old = MANIFEST.read_bytes()
    new = old + b"".join((json.dumps(row, allow_nan=False) + "\n").encode() for row in rows)
    temporary = MANIFEST.with_suffix(".tmp")
    temporary.write_bytes(new)
    journal = CACHE / "ingest.json"
    write_json(journal, {"previous": job["base_sha256"], "next": hashlib.sha256(new).hexdigest(), "files": files})
    temporary.replace(MANIFEST)
    finish_manifest(journal)
    print(f"Archived step {start - 1}/{job['total']} · {qualified(read_lines(MANIFEST))} qualified train pairs",
          flush=True)


def execute(job, timeout):
    first, last = job["start"], job["start"] + len(job["rows"]) - 1
    tag = f"{first:05d}-{last:05d}"
    slug = f"pfwarp-t4-teacher-{tag}"
    kernel = f"{OWNER}/{slug}"
    directory = CACHE / tag
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "submission.json"
    if receipt.is_file():
        remote = json.loads(receipt.read_text())
        if remote["job_sha256"] != job["job_sha256"]:
            raise ValueError("An earlier job owns this candidate range")
        version = remote["version"]
    else:
        make_kernel(job, directory / "job", slug)
        quota = free_hours()
        if quota < timeout / 3600:
            raise RuntimeError(f"Insufficient free Kaggle GPU quota ({quota:.2f} h)")
        intent = directory / "dispatch.json"
        discovered = None
        if intent.is_file():
            if json.loads(intent.read_text())["job_sha256"] != job["job_sha256"]:
                raise ValueError("The prior submission intent has a different manifest")
            try:
                discovered = cli("kernels", "status", f"{kernel}/1")
            except RuntimeError as error:
                if "404" not in str(error) and "not found" not in str(error).lower():
                    raise
        if discovered and "KernelWorkerStatus." in discovered:
            version = 1
        else:
            write_json(intent, {"job_sha256": job["job_sha256"]})
            result = cli("kernels", "push", "-p", str(directory / "job"),
                         "--accelerator", "NvidiaTeslaT4", "--timeout", str(timeout))
            match = re.search(r"Kernel version (\d+) successfully pushed", result)
            if not match:
                raise RuntimeError(result.strip())
            version = int(match.group(1))
            print(result.strip(), flush=True)
        write_json(receipt, {"job_sha256": job["job_sha256"], "version": version, "free_hours_before": quota})
    qualified_name = f"{kernel}/{version}"
    transient_failures = 0
    terminal_error = None
    while True:
        try:
            status = cli("kernels", "status", qualified_name)
        except (subprocess.TimeoutExpired, RuntimeError) as error:
            transient_failures += 1
            if transient_failures >= 4 or (isinstance(error, RuntimeError) and not re.search(r"5\d\d|connection|timeout", str(error), re.I)):
                raise
            sleep(20)
            continue
        transient_failures = 0
        if "KernelWorkerStatus.COMPLETE" in status:
            break
        if not re.search(r"KernelWorkerStatus\.(RUNNING|QUEUED|PENDING|PREPARING)", status):
            terminal_error = status.strip()
            break
        sleep(35)
    output = directory / "output"
    output.mkdir(exist_ok=True)
    cli("kernels", "output", qualified_name, "-p", str(output), "--page-size", "100", "--quiet")
    if (output / "run.json").is_file():
        ingest(output, job, qualified_name, allow_partial=terminal_error is not None)
    if terminal_error is not None:
        raise RuntimeError(terminal_error)
    if not (output / "run.json").is_file():
        raise ValueError("Kaggle completed without publishing a label inventory")


def already_ingested(job):
    lines = MANIFEST.read_bytes().splitlines(keepends=True)
    prefix = job["start"] - 1
    end = prefix + len(job["rows"])
    if len(lines) == prefix:
        return False
    if hashlib.sha256(b"".join(lines[:prefix])).hexdigest() != job["base_sha256"]:
        raise ValueError("The archive no longer contains the planned input prefix")
    present = lines[prefix:end]
    receipt = ARCHIVE / "training_logs/kaggle_t4" / f"{job['start']:05d}-{prefix + len(present):05d}.json"
    if not receipt.is_file() or json.loads(receipt.read_text())["platform"]["job_sha256"] != job["job_sha256"]:
        raise ValueError("No matching Stage 1 receipt covers the advanced archive")
    if [json.loads(row)["sample_id"] for row in present] != [row["sample_id"] for row in job["rows"][:len(present)]]:
        raise ValueError("Output from the pending job does not match the advanced archive")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=48)
    parser.add_argument("--timeout", type=int, default=2700)
    parser.add_argument("--max-jobs", type=int, default=0, help="Zero runs until the dataset target or free quota.")
    args = parser.parse_args()
    if not 8 <= args.rows <= 96 or not 300 <= args.timeout <= 7200 or args.max_jobs < 0:
        parser.error("Use 8–96 rows, a timeout of 300–7200 seconds, and a nonnegative max-jobs value")
    if not GATE.is_file() or json.loads(GATE.read_text()).get("approved_batch_size_per_gpu") != 4:
        raise RuntimeError("The paired batch=4 benchmark has not been approved")
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = CACHE / "ingest.json"
        if journal.is_file():
            finish_manifest(journal)
        verify(ARCHIVE, ARCHIVE / "MANIFEST.json")
        completed = 0
        pending_file = CACHE / "pending_job.json"
        while not args.max_jobs or completed < args.max_jobs:
            if pending_file.is_file():
                saved = json.loads(pending_file.read_text())
                if already_ingested(saved["job"]):
                    pending_file.unlink()
                    continue
            else:
                job = pending_plan(args.rows)
                if job is None:
                    print("No additional Teacher labeling required from the current source registry.", flush=True)
                    return
                saved = {"job": job, "timeout": args.timeout}
                write_json(pending_file, saved)
            execute(saved["job"], saved["timeout"])
            pending_file.unlink()
            completed += 1


if __name__ == "__main__":
    main()
