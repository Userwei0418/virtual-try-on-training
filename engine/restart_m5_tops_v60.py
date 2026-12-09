"""Restore the local try-on ports and verify actual five-switch Chrome paints."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from training.archive import sha256, write_json


BASELINE = Path("artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors")
FAST_ADAPTER = Path("artifacts_archive/v60/checkpoints/fashn_v15_fast_lora_m5_576x384.safetensors")
ENV = {**os.environ, "OMP_NUM_THREADS": "2"}


def listeners(port):
    process = subprocess.run(["lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True)
    return [int(pid) for pid in process.stdout.split()]


def stop_server(port, expected):
    for pid in listeners(port):
        detail = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
        if expected not in detail:
            raise RuntimeError(f"Port {port} is held by a process outside this try-on project")
        os.kill(pid, signal.SIGTERM)
    deadline = monotonic()+20
    while listeners(port):
        if monotonic() >= deadline:
            raise TimeoutError(f"Try-on server failed to release port {port}")
        sleep(.25)


def start_server(command, log):
    with log.open("ab", buffering=0) as stream:
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, env=ENV)


def verify_startup(adapter, web, backend, *, rope_scale=1.):
    expected = sha256(adapter)
    deadline = monotonic()+100
    while monotonic() < deadline and (web is None or web.poll() is None) and backend.poll() is None:
        try:
            with urlopen("http://127.0.0.1:8768/", timeout=2) as response:
                html = response.read().decode()
            with urlopen("http://127.0.0.1:8769/health", timeout=2) as response:
                health = json.load(response)
            if ("data-garment-picker=\"enabled\"" in html and health["ready"] and health["live_mirror"]
                    and not health["keyframe_warming"] and health["lora_sha256"] == expected
                    and health["keyframe_canvas_hw"] == [576, 384]
                    and health.get("keyframe_mlx_rope_scale", 1.) == rope_scale):
                return health
        except (URLError, TimeoutError):
            pass
        sleep(.75)
    raise RuntimeError("Frontend and MLX adapter did not become healthy after restart")


def serve(adapter, logs, *, backend_only=False):
    web = None
    if not backend_only:
        stop_server(8768, "http.server 8768")
    stop_server(8769, "engine.realtime_v30 --port 8769")
    if not backend_only:
        web = start_server([sys.executable, "-m", "http.server", "8768", "--bind", "127.0.0.1", "--directory", "dist"], logs / "web.log")
    if adapter == FAST_ADAPTER:
        profile = ["--fast-canvas", "8769"]
    elif adapter == BASELINE:
        profile = ["--rollback", "8769"]
    else:
        profile = ["candidate", "8769", str(adapter)]
    backend = start_server(["bash", "engine/run_local_tryon.sh", *profile], logs / "mlx.log")
    return verify_startup(adapter, web, backend, rope_scale=1.5 if adapter == FAST_ADAPTER else 1.)


def chrome(report, log):
    with log.open("ab", buffering=0) as stream:
        subprocess.run([sys.executable, "-u", "-m", "engine.bench_garment_switch_v60", "--headful", "--catalog-only-switches",
            "--clip", ".cache/v60/local-serving/half-body-flow-720p.y4m", "--upload", ".cache/v60/upload-test.jpg",
            "--steady-seconds", "36", "--timeout", "75", "--output", str(report)],
            env=ENV, stdout=stream, stderr=subprocess.STDOUT, check=True)
    report_data = json.loads(report.read_text())
    gates = report_data["gates"]
    return all(gates[key] for key in ("five_switches_without_stale_garment", "display_at_least_24_fps", "cached_switches_at_most_9s"))


def restore(args):
    args.output.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)
    initial = FAST_ADAPTER if args.fast_canvas else args.adapter
    if args.fast_canvas and not initial.is_file():
        raise FileNotFoundError(initial)
    failures = []
    selection = list(dict.fromkeys([initial, BASELINE]))
    for adapter in selection:
        label = "step1250" if adapter == BASELINE else "candidate"
        try:
            health = serve(adapter, args.logs, backend_only=args.backend_only)
            write_json(args.output / f"{label}-health.json", health)
            if not chrome(args.output / f"{label}-chrome-five-switches.json", args.logs / f"{label}-chrome.log"):
                raise RuntimeError("Foreground Chrome five-switch gate missed")
            write_json(args.output / "release.json", {"adapter": str(adapter), "adapter_sha256": sha256(adapter),
                "promoted": adapter != BASELINE, "foreground_gate_passed": True, "attempt_failures": failures})
            return
        except (OSError, RuntimeError, TimeoutError, subprocess.CalledProcessError) as error:
            failures.append({"adapter": str(adapter), "reason": str(error)})
    write_json(args.output / "release.json", {"adapter_requested": str(initial), "promoted": False,
        "foreground_gate_passed": False, "attempt_failures": failures})
    raise RuntimeError("Local restore or foreground verification failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    adapters = cli.add_mutually_exclusive_group()
    adapters.add_argument("--adapter", type=Path, default=BASELINE)
    adapters.add_argument("--fast-canvas", action="store_true", help="Load the approved fast-canvas adapter with RoPE 1.5")
    cli.add_argument("--backend-only", action="store_true", help="Keep the frontend running during the reload")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--logs", type=Path, required=True)
    restore(cli.parse_args())
