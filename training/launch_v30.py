"""Attach the named V3 Colab assignment and release it after its durable push."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from training.archive import write_json
from training.launch_colab import (
    HOME_CLI, REPOSITORY, REMOTE_WORKSPACE, balance, output, prepare_worker,
)
from training.launch_v20 import ssh_transport

INCLUDE = "artifacts_archive/v30/**"


def start(before, reuse):
    branch = output(["git", "branch", "--show-current"]).strip()
    match = re.fullmatch(r"runs/v30-([0-9]{8}T[0-9]{6}Z)", branch)
    if not match:
        raise ValueError("The active branch is not a V3.0 run")
    session = f"pfwarp-v30-{match[1]}"
    cache = Path(".cache") / session
    cache.mkdir(parents=True, exist_ok=True)
    key = cache / "runner_ed25519"
    if not key.is_file():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    launch_file, access_file = cache / "worker.py", cache / "deploy_key_record.json"
    transport = ssh_transport(key)
    cli = str(HOME_CLI)
    listing = output([cli, "sessions"])
    if not any(line.startswith(f"[{session}]") and any(gpu in line for gpu in ("A100", "H100")) for line in listing.splitlines()):
        raise ValueError("The named H100/A100 runtime must be active before attachment")
    log = Path(".cache/colab-monitor-logs") / f"{session}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    normal_exit = False
    try:
        if not reuse or not access_file.is_file():
            prepare_worker(cli, session, launch_file, access_file, branch, lfs_include=INCLUDE, run_code=transport)
        args = ["-u", "-m", "training.colab_v30", "--branch", branch, "--usage-before", str(before)]
        transport(cli, session, launch_file, f"""
import os
import subprocess
import sys
os.chdir({REMOTE_WORKSPACE!r})
command = [sys.executable, *{args!r}]
with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as child:
    for line in child.stdout:
        print(line, end='', flush=True)
    sys.exit(child.wait())
""", log=log)
        normal_exit = True
    finally:
        # A recoverable attachment error keeps the runtime available for inspection.
        if normal_exit:
            subprocess.run([cli, "stop", "-s", session], check=True)
            after = balance(cli)
            write_json(cache / "usage.json", {"before": before, "after": after, "consumed": round(before - after, 2),
                                            "runtime_released": True, "session": session})
            if access_file.is_file():
                key_id = json.loads(access_file.read_text())["deploy_key_id"]
                subprocess.run(["gh", "api", "-X", "DELETE", f"repos/{REPOSITORY}/keys/{key_id}"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=float, required=True)
    p.add_argument("--reuse", action="store_true")
    start(**vars(p.parse_args()))
