"""Collect one submitted Student retry without overwriting any earlier attempt."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from training.archive import sha256, verify, write_json


def follow(submission):
    receipt = json.loads(submission.read_text())
    version = receipt["version"]
    qualified = f"{receipt['kernel']}/{version}"
    output = Path("artifacts_archive/v40/training_logs/milestone1/student")
    destination = output / f"version-{version:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    cli = [sys.executable, ".cache/kaggle-t4-parity/kaggle_cli.py"]
    old = ""
    while True:
        try:
            result = subprocess.run([*cli, "kernels", "status", qualified], capture_output=True, text=True,
                                    stdin=subprocess.DEVNULL, timeout=60, check=True)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            sleep(40)
            continue
        status = result.stdout.strip()
        if status != old:
            print(status, flush=True)
            old = status
        if any(word in status for word in ("QUEUED", "RUNNING", "PENDING", "PREPARING")):
            sleep(40)
        else:
            break
    subprocess.run([*cli, "kernels", "output", qualified, "-p", str(destination), "--page-size", "100", "--quiet"],
                   stdin=subprocess.DEVNULL, timeout=10800, check=True)
    markers = sorted(destination.rglob("snapshot-*/MANIFEST.json"))
    for marker in markers:
        verify(marker.parent, marker)
    recorded = {**receipt, "artifact_directory": destination.name, "status": status,
                "verified_snapshots": len(markers)}
    write_json(destination / "kaggle_receipt.json", recorded)
    if "COMPLETE" not in status or not markers:
        raise RuntimeError(f"Kaggle Student retry did not complete: {status}")
    latest = markers[-1]
    logs = latest.parent / "training_logs"
    result = json.loads((logs / "m1_worker_result.json").read_text())
    environment = json.loads((logs / "m1_training_environment.json").read_text())
    if (result["status"] != "complete" or result["mode"] != "student"
            or result["epochs_completed"] != receipt["end_epoch"]
            or environment["inputs_sha256"] != receipt["input_sha256"]):
        raise RuntimeError("The finished Student retry did not match the submitted frozen-data run")
    recorded["resume_manifest_sha256"] = sha256(latest)
    write_json(output / "kaggle_receipt.json", recorded)
    print(f"Verified Kaggle Student version {version} through epoch {result['epochs_completed']}/45", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    follow(parser.parse_args().submission)
