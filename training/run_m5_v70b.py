"""Run V7.0-B serially on the M5 and restore the loopback mirror on exit."""

import argparse
from datetime import datetime, time as local_time, timedelta
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from engine.restart_m5_tops_v60 import listeners, start_server, stop_server
from training.archive import sha256, write_json


ARCHIVE = Path("artifacts_archive/v70/m5-v70b-overnight")
LOGS = Path(".cache/v70b")
ADAPTER = Path("artifacts_archive/v60/checkpoints/fashn_v15_fast_lora_m5_576x384.safetensors")
HD_REFERENCE = Path(".cache/v70a3/final/hd-source-layers.npz")
ENV = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}


def status(phase, **details):
    write_json(ARCHIVE / "pipeline-status.json", {
        "phase": phase, "updated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), **details,
    })


def phase(module, name, *args):
    status(name)
    command = [sys.executable, "-u", "-m", module, *map(str, args)]
    with (LOGS / f"{name}.log").open("ab", buffering=0) as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=ENV, check=True)


def stop_backend():
    owners = listeners(8769)
    stop_server(8769, "engine.realtime_v30 --port 8769")
    until = monotonic() + 35
    for pid in owners:
        while subprocess.run(["ps", "-p", str(pid), "-o", "pid="], stdout=subprocess.DEVNULL).returncode == 0:
            if monotonic() >= until:
                raise RuntimeError(f"The previous local model process {pid} has not exited")
            sleep(.25)


def camera_eval(output, adapter):
    phase("engine.evaluate_experience_v70", f"camera_{output.name}", "--output", output, "--camera-only",
          "--hd-reference", HD_REFERENCE, "--adapter", adapter, "--cache-limit-mib", 512,
          "--revision", output.name, "--prior-revision", "V7.0-A.3")


def restore():
    stop_backend()
    stop_server(8768, "http.server 8768")
    web = start_server([sys.executable, "-m", "http.server", "8768", "--bind", "127.0.0.1", "--directory", "dist"],
                       LOGS / "web.log")
    backend = start_server(["bash", "engine/run_local_tryon.sh", "serve", "8769"], LOGS / "mirror.log")
    subprocess.run(["taskpolicy", "-B", "-p", str(backend.pid)], check=False)
    until = monotonic() + 360
    while monotonic() < until and backend.poll() is None and web.poll() is None:
        try:
            with urlopen("http://127.0.0.1:8768/?garments=preview", timeout=4) as answer:
                html = answer.read().decode()
            with urlopen("http://127.0.0.1:8769/health", timeout=4) as answer:
                health = json.load(answer)
            if health["live_mirror"] and not health["keyframe_warming"]:
                assert "garment-picker" in html and health["keyframe_worker_pid"] is None
                assert health["hd_framing"] == "wide-centered-desktop-extension"
                assert health["keyframe_mlx_options"]["quantize"]
                write_json(ARCHIVE / "service-restored.json", {"ports": [8768, 8769], "health": health})
                return
        except OSError:
            pass
        sleep(2)
    raise RuntimeError("Could not verify both restored ports")


def run(label_deadline, resume=False):
    failure = None
    with (LOGS / "exclusive-m5.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop_backend()
        try:
            alpha = ARCHIVE / "evaluations" / "alpha-gate"
            if not (alpha / "model-quality.json").is_file():
                camera_eval(alpha, ADAPTER)
            quality = json.loads((alpha / "model-quality.json").read_text())
            if any(quality[pose]["face_alpha"] != 0. for pose in ("desk", "hd")):
                raise ValueError("The patched collar must preserve zero face alpha")
            kwargs = ("--output", ARCHIVE / "labels", "--mode", "label", "--maskless",
                      "--cache-limit-mib", 512, "--deadline", label_deadline)
            try:
                if not (ARCHIVE / "teacher-stage-complete.json").is_file():
                    phase("training.label_m5_v60", "native_teacher", *kwargs)
                    progress = json.loads((ARCHIVE / "labels/teacher-progress.json").read_text())
                    write_json(ARCHIVE / "teacher-stage-complete.json", progress)
            except subprocess.CalledProcessError as error:
                # Keep each completed receipt even if the Teacher process failed late.
                write_json(ARCHIVE / "teacher-interruption.json", {"exit_code": error.returncode})
            phase("training.complete_m5_v70b", "training_and_eval", "train")
        except BaseException as error:
            failure = f"{type(error).__name__}: {error}"
            write_json(ARCHIVE / "pipeline-interruption.json", {"failure": failure})
        finally:
            status("restoring_mirror")
            restore()
        phase("training.complete_m5_v70b", "archiving_and_publishing", "publish")
        status("finished", failure=failure, mirror_restored=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--labels-until", type=float)
    cli.add_argument("--restore-only", action="store_true")
    args = cli.parse_args()
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.restore_only:
        with (LOGS / "exclusive-m5.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            restore()
    else:
        zone = ZoneInfo("Asia/Shanghai")
        now = datetime.now(zone)
        deadline = datetime.combine(now.date(), local_time(4, 45), zone)
        if deadline <= now:
            deadline += timedelta(days=1)
        def terminate(_signal, _frame):
            raise KeyboardInterrupt("Nightly supervisor interrupted")

        signal.signal(signal.SIGTERM, terminate)
        effective_deadline = args.labels_until or deadline.timestamp()
        write_json(ARCHIVE / "run-window.json", {"started_at": now.isoformat(),
                   "label_deadline": datetime.fromtimestamp(effective_deadline, zone).isoformat(),
                   "planned_continuation_updates": 600})
        run(effective_deadline)
