"""One-command V6 resume. Requires renewed user authorization before any cloud access."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZIP_DEFLATED, ZipFile

from training.archive import write_json
from training.resume_v60_inputs import GARMENTS, V53, V60, build


ROOT = Path(__file__).resolve().parents[1]
DECISION = V60 / "evaluations/teacher-preprocessing-decision.json"
PROGRESS = V60 / "training_logs/resume-worker.json"
PROTECTED_COLAB = "pfwarp-v40-m1-student-epoch3"
LEGACY_COLAB = "pfwarp-v60-l4-feasibility-r2"
PRIVATE_MARKER = re.compile(r"(?i)wechat|user_webcam|private[-_/]replay|9cbd03bc|306ffc075dce55f64015eb71a7f74610|\.cache/|__pycache__")


def command(arguments, **kwargs):
    return subprocess.run([str(item) for item in arguments], check=True, **kwargs)


def capture(arguments):
    return command(arguments, text=True, stdout=subprocess.PIPE).stdout


def read_decision():
    path = ROOT / DECISION
    if not path.is_file():
        raise ValueError("The full local Teacher matrix has no completed preprocessing decision")
    decision = json.loads(path.read_text())
    if not decision.get("resume_ready") or decision.get("pairs_reviewed") != 16:
        raise ValueError("The 16-pair quality decision has not cleared the resume gate")
    for variant in "ABCD":
        path = ROOT / V60 / f"evaluations/teacher-ablation/{variant}-metrics.json"
        if json.loads(path.read_text()).get("completed") != 16:
            raise ValueError(f"Incomplete local Teacher variant {variant}")
    return decision


def start_colab(args, local, revision):
    cli = str(args.colab)
    # Initial CLI request inherits the terminal. The CLI can refresh its own
    # credentials, display a new authorization URL, and read the hidden code.
    command([cli, "sessions"])
    sessions = capture([cli, "sessions"])
    balance = capture([cli, "usage"])
    units = re.search(r"Current balance:\s*([\d.]+)", balance)
    if not units or float(units[1]) <= 0:
        raise RuntimeError("Colab has no verified existing compute units")
    prefix = f"pfwarp-v60-{revision}"
    names = [f"{prefix}-{gpu.lower()}" for gpu in ("H100", "A100", "L4", "T4")]
    existing = next((name for name in names if f"[{name}]" in sessions), None)
    session = existing or (LEGACY_COLAB if f"[{LEGACY_COLAB}]" in sessions else None)
    if session is None:
        for gpu, candidate in zip(("H100", "A100", "L4", "T4"), names, strict=True):
            result = subprocess.run([cli, "new", "--session", candidate, "--gpu", gpu])
            if result.returncode == 0 and f"[{candidate}]" in capture([cli, "sessions"]):
                session = candidate
                break
    if not session or session == PROTECTED_COLAB:
        raise RuntimeError("No independent Colab accelerator was allocated")

    key = (ROOT / ".cache/v40-milestone1/colab_runner_ed25519").resolve()
    proxy = shlex.join([cli, "ssh", "--proxy-mode", "--force", "-s", session, "-i", str(key)])
    with TemporaryDirectory(prefix="v60-ssh-", dir="/tmp") as directory:
        socket = str(Path(directory) / "control")
        master = ["ssh", "-o", f"ProxyCommand={proxy}", "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                  "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={local.parent / 'known_hosts'}",
                  "-i", str(key), "-M", "-S", socket, "-N", "root@colab-runtime"]
        attached = subprocess.Popen(master, stdin=subprocess.DEVNULL, start_new_session=True)
        remote = ["ssh", "-S", socket, "root@colab-runtime"]
        cwd = f"/content/{prefix}"
        try:
            for _ in range(30):
                check = subprocess.run(["ssh", "-S", socket, "-O", "check", "root@colab-runtime"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if check.returncode == 0:
                    break
                if attached.poll() is not None:
                    raise RuntimeError("Failed to attach the authorized training runtime")
                sleep(1)
            else:
                raise RuntimeError("Colab SSH connection timed out")
            command([*remote, f"mkdir -p {cwd}"])
            remote_state = capture([*remote, f"cd {cwd} && test ! -s {PROGRESS} || cat {PROGRESS}"])
            legacy = capture([*remote, "cd /content/v60-feasibility 2>/dev/null || exit 0; "
                              "test ! -f train-run.pid || { kill -0 $(cat train-run.pid) 2>/dev/null && echo active; }; "
                              "find artifacts_archive/v60/evaluations/calibration_raw -maxdepth 1 -name '*.png' "
                              "2>/dev/null | wc -l; exit 0"]).splitlines() if session == LEGACY_COLAB else []
            write_json(local.parent / "colab-resume-check.json", {"session": session,
                       "remote_progress": json.loads(remote_state) if remote_state.strip() else None,
                       "legacy_calibration_count": int(legacy[-1]) if legacy else None,
                       "legacy_training_active": "active" in legacy})
            if "active" in legacy:
                raise RuntimeError("The prior preprocessing job is still running on the V6 runtime. Existing results were protected.")
            transport = f"ssh -S {shlex.quote(socket)}"
            excludes = ["--exclude=*.mp4", "--exclude=*private*", "--exclude=*wechat*", "--exclude=__pycache__", "--exclude=.cache"]
            for item in ("training", "engine", "dist", "data", str(V53), str(V60), "resume-inputs.json", "step1250.safetensors"):
                command(["rsync", "-aR", "--ignore-existing", *excludes, "-e", transport, item,
                         f"root@colab-runtime:{cwd}/"], cwd=local)
            command([*remote, f"cd {cwd} || exit 1; if test -f worker.exit && test $(cat worker.exit) = 0; then exit 0; fi; "
                             "test ! -f worker.exit || mv worker.exit worker.previous-exit; "
                             "nohup flock -n resume.lock sh -c 'python -u -m training.resume_v60_worker; "
                             "echo $? > worker.exit.tmp; mv worker.exit.tmp worker.exit' >> worker.log 2>&1 </dev/null &"])
            while True:
                command(["rsync", "-a", "-e", transport, f"root@colab-runtime:{cwd}/{V60}/", local / V60])
                code = capture([*remote, f"cd {cwd} && test ! -f worker.exit || cat worker.exit"]).strip()
                if code:
                    if session in names:
                        command([cli, "stop", "--session", session])
                    if code != "0":
                        raise RuntimeError(f"Colab V6 worker exited {code}; synchronized progress remains available")
                    return
                sleep(40)
        finally:
            attached.terminate()


KAGGLE_JOB = '''
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

def extract(archive_path, destination):
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.is_absolute() or '..' in path.parts or '.cache' in path.parts or any(
                    token in name.lower() for token in ('wechat', 'private-replay', 'user_webcam', '9cbd03bc')):
                raise RuntimeError('Unexpected resume payload path')
        archive.extractall(destination)

working = Path('/kaggle/working')
inputs = Path('/kaggle/input')
work = Path('/tmp/v60-workspace')
work.mkdir(exist_ok=True)
input_zip, = inputs.rglob('inputs.zip')
extract(input_zip, work)
if NUMBER > 1:
    previous, = inputs.rglob('progress.zip')
    extract(previous, work)
subprocess.run([sys.executable, '-u', '-m', 'training.resume_v60_worker', '--dual-t4-window', str(WINDOW)],
               cwd=work, check=True)
archive_root = work / 'artifacts_archive/v60'
with ZipFile(working / 'progress.zip', 'w', ZIP_DEFLATED) as zipfile:
    for path in sorted(archive_root.rglob('*')):
        if path.is_file() and not path.is_symlink() and path.suffix != '.tmp':
            zipfile.write(path, path.relative_to(work))
'''


def zip_inputs(work, destination):
    with ZipFile(destination, "w", ZIP_DEFLATED) as bundle:
        for item in ("training", "engine", "dist", "data", str(V53), str(V60), "resume-inputs.json", "step1250.safetensors"):
            path = work / item
            members = (path,) if path.is_file() else sorted(path.rglob("*"))
            for file in members:
                name = file.relative_to(work).as_posix()
                if file.is_symlink() or PRIVATE_MARKER.search(name) or file.suffix.lower() == ".mp4":
                    continue
                if file.is_file():
                    bundle.write(file, name)


def start_kaggle(args, work, revision):
    cli = [str(args.kaggle)]
    owner = args.kaggle_owner
    slug = f"v60-{revision}-inputs"
    dataset = f"{owner}/{slug}"
    kit = work.parent / "kaggle-input"
    kit.mkdir(exist_ok=True)
    previous_zip = kit / "inputs.zip"
    if not previous_zip.exists():
        zip_inputs(work, previous_zip)
    write_json(kit / "dataset-metadata.json", {"id": dataset, "title": slug, "licenses": [{"name": "other"}]})
    status = subprocess.run([*cli, "datasets", "status", dataset], capture_output=True, text=True)
    if status.returncode:
        if not re.search(r"404|not found", status.stderr, re.I):
            raise RuntimeError("Kaggle private dataset status is unavailable")
        command([*cli, "datasets", "create", "-p", kit])
    window = args.kaggle_window
    index = 1
    last = None
    while True:
        name = f"v60-{revision}-{index:03d}"
        reference = f"{owner}/{name}"
        job = work.parent / name
        job.mkdir(exist_ok=True)
        (job / "resume.py").write_text(f"NUMBER = {index}\nWINDOW = {window}\n" + KAGGLE_JOB)
        write_json(job / "kernel-metadata.json", {"id": reference, "title": name, "code_file": "resume.py",
                   "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
                   "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
                   "dataset_sources": [dataset], "competition_sources": [], "kernel_sources": [last] if last else []})
        query = subprocess.run([*cli, "kernels", "status", reference], capture_output=True, text=True)
        if query.returncode:
            if not re.search(r"404|not found", query.stderr, re.I):
                raise RuntimeError("Kaggle job status is unavailable")
            quota = re.search(r"^GPU\s+[\d.]+h\s+([\d.]+)h\s+", capture([*cli, "quota"]), re.M)
            if not quota or float(quota[1]) < 4.:
                raise RuntimeError("Less than four free Kaggle GPU hours are verified for the next window")
            command([*cli, "kernels", "push", "-p", job, "--accelerator", "NvidiaTeslaT4", "--timeout", "14400"])
            sleep(12)
        while True:
            status = capture([*cli, "kernels", "status", reference])
            if re.search(r"\bCOMPLETE\b", status, re.I):
                break
            if not re.search(r"\b(RUNNING|QUEUED|PENDING|PREPARING)\b", status, re.I):
                raise RuntimeError(f"Kaggle window {index} did not complete; previous progress is retained")
            sleep(40)
        out = job / "output"
        out.mkdir(exist_ok=True)
        progress = out / "progress.zip"
        if not progress.is_file():
            command([*cli, "kernels", "output", reference, "-p", out])
        with ZipFile(progress) as bundle:
            for name in bundle.namelist():
                path = Path(name)
                if (path.is_absolute() or ".." in path.parts or not path.is_relative_to(V60)
                        or PRIVATE_MARKER.search(name) or path.suffix.lower() == ".mp4"):
                    raise ValueError(f"Unexpected Kaggle progress file {name}")
            bundle.extractall(work)
        report = json.loads((work / PROGRESS).read_text())
        if report["stage"] == "ready_for_local_phase7":
            return
        last, index = reference, index + 1


def local_phase7(work, adapter):
    output = work / V60 / "evaluations/fixtures"
    common = [sys.executable, "-m", "engine.evaluate_v60_fixtures", "--root", ROOT / "artifacts_archive",
              "--lora", adapter, "--weights", ROOT / ".cache/v4-fashn-weights",
              "--source", ROOT / ".cache/fashn-src/src/fashn_vton", "--fast"]
    if not (output / "fixture-measurements.json").is_file():
        command([*common, "--output", output], cwd=ROOT)
    clip = ROOT / ".cache/v60/private-input/replay-source.mp4"
    if clip.is_file():
        private = ROOT / ".cache/v60/private-replay" / f"resume-{work.parent.name}"
        private.mkdir(parents=True, exist_ok=True)
        command([*common, "--output", private, "--private-clip", clip,
                 "--private-viewport", 331, 574, 1749, 976], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("colab", "kaggle"), required=True)
    parser.add_argument("--user-authorized-cloud", action="store_true")
    parser.add_argument("--colab", type=Path, default=Path.home() / ".local/bin/colab")
    parser.add_argument("--kaggle", type=Path, default=ROOT / ".cache/kaggle-t4-parity/cli/bin/kaggle")
    parser.add_argument("--kaggle-owner", default="zhouwei04")
    parser.add_argument("--kaggle-window", type=int, default=230)
    args = parser.parse_args()
    if not args.user_authorized_cloud:
        parser.error("A new explicit user authorization is required before requesting cloud resources")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.kaggle_owner) or not 1 <= args.kaggle_window <= 240:
        parser.error("Use a valid Kaggle owner and 1–240 pairs per GPU per window")
    decision = read_decision()
    revision = sha256(json.dumps(decision, sort_keys=True).encode()).hexdigest()[:12]
    work = ROOT / V60 / "runs" / revision / "workspace"
    pending_profiles = ROOT / V60 / "runs" / revision
    pending_profiles.mkdir(parents=True, exist_ok=True)
    receipt = build(ROOT, work, decision)
    print(f"Prepared {receipt['attempts']} approved candidates for {args.provider}", flush=True)
    if args.provider == "colab":
        start_colab(args, work, revision)
    else:
        start_kaggle(args, work, revision)
    adapter = work / V60 / "checkpoints/fashn_v15_fast_lora_v60.safetensors"
    local_phase7(work, adapter)
    command([sys.executable, "-m", "engine.verify_release_v60", "--archive", work / V60, "--adapter", adapter], cwd=ROOT)
    command([sys.executable, "-m", "training.archive_v60", "--archive", work / V60, "--garments", work / GARMENTS,
             "--people", work / V53], cwd=ROOT)
    command([sys.executable, "-m", "training.archive_v60", "--archive", work / V60, "--verify"], cwd=ROOT)


if __name__ == "__main__":
    main()
