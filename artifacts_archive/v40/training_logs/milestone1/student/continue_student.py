"""Resume verified private student tranches, bounded by the remaining free GPU quota."""
import base64
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep
from zipfile import ZipFile, ZIP_DEFLATED

from training.archive import sha256, verify, write_json

stage = Path(".cache/v40-milestone1")
output = Path("artifacts_archive/v40/training_logs/milestone1/student")
dataset = "zhouwei04/pfwarp-m1-input-20261206"
digest = sha256(stage / "input/inputs.json")
cli = [sys.executable, ".cache/kaggle-t4-parity/kaggle_cli.py"]
HORIZON = 45
MAX_RUN_SECONDS = 12 * 3600
MAX_OUTPUT_BYTES = 19_000_000_000


def call(*args, timeout=120):
    run = subprocess.run([*cli, *args], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    if run.returncode:
        raise RuntimeError(f"Kaggle command failed: {' '.join(args[:2])}")
    return run.stdout


def get_previous(receipt, destination):
    destination = destination.resolve()
    snapshots = sorted(destination.glob("snapshots/snapshot-*/MANIFEST.json"))
    if not snapshots:
        snapshots = sorted(destination.rglob("snapshot-*/MANIFEST.json"))
    marker = snapshots[-1]
    verify(marker.parent, marker)
    logs = marker.parent / "training_logs"
    result = json.loads((logs / "m1_worker_result.json").read_text())
    env = json.loads((logs / "m1_training_environment.json").read_text())
    epochs = result["epochs_completed"]
    if result["status"] != "complete" or result["mode"] != "student" or env["inputs_sha256"] != digest:
        raise ValueError("Student resume requires a completed tranche with the same frozen training data")
    history = [row for row in map(json.loads, (logs / "v31_metrics_history.jsonl").read_text().splitlines())
               if row["event"] == "epoch"]
    if [item["epoch"] for item in history] != list(range(1, epochs + 1)):
        raise ValueError("The training history is not continuous")
    return epochs, marker, max(item["seconds"] for item in history[-3:])


def write_job(folder, end, previous_kernel, marker):
    with ZipFile(folder / "program.zip", "w", ZIP_DEFLATED) as bundle:
        for source in sorted(Path("training").glob("*.py")):
            bundle.write(source)
    program = base64.b64encode((folder / "program.zip").read_bytes()).decode()
    last_hash = sha256(marker)
    script = f"""import base64, hashlib, io, sys, zipfile
from pathlib import Path
import torch
if torch.cuda.device_count() != 2 or any('T4' not in torch.cuda.get_device_name(i) for i in range(2)):
    raise RuntimeError('Expected two free Kaggle T4 GPUs')
root = Path('/kaggle/working')
code = root / 'program'
with zipfile.ZipFile(io.BytesIO(base64.b64decode({program!r}))) as bundle:
    bundle.extractall(code)
sys.path.insert(0, str(code))
from training.milestone1_worker import run
from training.archive import sha256
mounts = Path('/kaggle/input')
source = next(p.parent for p in mounts.rglob('inputs.json') if sha256(p) == {digest!r})
resume = next(p.parent for p in mounts.rglob('MANIFEST.json')
              if p.parent.name == {marker.parent.name!r} and sha256(p) == {last_hash!r})
run('student', source, Path('/tmp/pfwarp-m1-student'), root / 'snapshots',
    {digest!r}, 1500, {HORIZON}, {end}, resume_snapshot=resume, resume_sha256={last_hash!r})
"""
    (folder / "student.py").write_text(script)
    key = f"zhouwei04/pfwarp-m1-student-20261206-e{end:02d}"
    write_json(folder / "kernel-metadata.json", {"id": key, "title": f"PF Warp M1 Student through epoch {end}",
               "code_file": "student.py", "language": "python", "kernel_type": "script", "is_private": True,
               "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": [dataset], "competition_sources": [], "kernel_sources": [previous_kernel]})
    return key


def follow(kernel):
    previous = None
    deadline = monotonic() + 24 * 3600
    while monotonic() < deadline:
        try:
            status = call("kernels", "status", kernel)
        except (RuntimeError, subprocess.TimeoutExpired):
            sleep(30)
            continue
        if status != previous:
            print(status.strip(), flush=True)
            previous = status
        if any(value in status.upper() for value in ("QUEUED", "RUNNING", "PENDING", "PREPARING")):
            sleep(45)
            continue
        if "COMPLETE" not in status.upper():
            raise RuntimeError(f"Kaggle Student did not complete: {status.strip()}")
        return status.strip()
    raise TimeoutError("Kaggle Student has not reached a terminal status")


def available_tranche(completed, marker, seconds, available_hours):
    files = json.loads(marker.read_text())["files"]
    resume_size = files["checkpoints/v31_resume.pt"]["bytes"]
    per_epoch_bytes = sum(item["bytes"] for name, item in files.items() if not name.startswith("checkpoints/v31_epoch_"))
    runtime_budget = min(MAX_RUN_SECONDS, math.floor(3600 * available_hours) - 90)
    for end in range(HORIZON, completed, -1):
        span = end - completed
        requested = max(3600, math.ceil(seconds * span * 1.55) + 900)
        periodic = sum(epoch % 10 == 0 or epoch == HORIZON for epoch in range(completed + 1, end + 1))
        projected_bytes = math.ceil(1.10 * (span * per_epoch_bytes + periodic * resume_size))
        if requested <= runtime_budget and projected_bytes <= MAX_OUTPUT_BYTES:
            return end, requested, projected_bytes
    raise RuntimeError(f"No validated free GPU window for training after epoch {completed}")


def submitted_tranche(completed, marker):
    digest = sha256(marker)
    receipts = [path for path in stage.glob("kaggle-student-e*/submission.json")
                if (record := json.loads(path.read_text()))["start_epoch"] == completed + 1
                and record["resume_sha256"] == digest]
    if len(receipts) > 1:
        raise ValueError(f"More than one Kaggle continuation was submitted after epoch {completed}")
    return receipts[0] if receipts else None


def download_result(qualified, target):
    for attempt in range(3):
        try:
            call("kernels", "output", qualified, "-p", str(target), "--page-size", "100", "--quiet", timeout=7200)
            return
        except (subprocess.TimeoutExpired, RuntimeError):
            if attempt == 2:
                raise
            sleep(45)


initial = output / "kaggle_receipt.json"
while not initial.is_file():
    sleep(30)
receipt = json.loads(initial.read_text())
destination = output / receipt.get("artifact_directory", ".")
completed, marker, measured = get_previous(receipt, destination)
while completed < HORIZON:
    submission = submitted_tranche(completed, marker)
    if submission is None:
        budget = re.search(r"^GPU\s+[\d.]+h\s+([\d.]+)h", call("quota"), re.M)
        if not budget:
            raise RuntimeError("The Kaggle free GPU quota could not be verified")
        end, reservation, projected_bytes = available_tranche(completed, marker, measured, float(budget[1]))
        folder = stage / f"kaggle-student-e{end:02d}"
        folder.mkdir(exist_ok=True)
        submission = folder / "submission.json"
        if submission.exists():
            raise ValueError(f"Existing submission {submission.name} belongs to a different checkpoint")
        kernel = write_job(folder, end, receipt["kernel"], marker)
        result = call("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4",
                      "--timeout", str(reservation), timeout=300)
        version = re.search(r"Kernel version (\d+) successfully pushed", result)
        published = re.search(r"https://www\.kaggle\.com/code/(zhouwei04/[a-z0-9-]+)", result)
        if not version or not published:
            raise RuntimeError("Kaggle did not confirm continuation")
        write_json(submission, {"kernel": published[1], "version": int(version[1]), "input_sha256": digest,
                               "start_epoch": completed + 1, "end_epoch": end, "resume_sha256": sha256(marker),
                               "runtime_seconds": reservation, "projected_output_bytes": projected_bytes,
                               "free_hours_before_start": float(budget[1])})
    receipt = json.loads(submission.read_text())
    end = receipt["end_epoch"]
    target = output / f"through-epoch-{end:02d}"
    target.mkdir(exist_ok=True)
    confirmed = target / "kaggle_receipt.json"
    if not confirmed.is_file():
        qualified = f"{receipt['kernel']}/{receipt['version']}"
        status = follow(qualified)
        download_result(qualified, target)
        for manifest in target.rglob("snapshot-*/MANIFEST.json"):
            verify(manifest.parent, manifest)
        receipt["status"] = status
        write_json(confirmed, receipt)
    receipt, destination = json.loads(confirmed.read_text()), target
    completed, marker, measured = get_previous(receipt, destination)
    if completed != end:
        raise ValueError("The verified Student checkpoint has a different end epoch")
    print(f"Verified V3.1 through epoch {completed}/{HORIZON}", flush=True)
