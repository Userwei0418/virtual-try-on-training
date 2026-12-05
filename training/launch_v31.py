"""Attach one dedicated Colab runtime, then release it after the durable V3.1 run."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from training.archive import write_json
from training.launch_colab import HOME_CLI, REPOSITORY, REMOTE_WORKSPACE, balance, output, prepare_worker
from training.launch_v20 import ssh_transport


def launch(before, mode, resume=False, reserve_source=()):
    branch = output(["git", "branch", "--show-current"]).strip()
    match = re.fullmatch(r"runs/v31-([0-9]{8}T[0-9]{6}Z)", branch)
    if match is None:
        raise ValueError("This launcher requires the isolated V3.1 run branch")
    session = f"pfwarp-v31-{match[1]}"
    cache = Path(".cache") / session
    cache.mkdir(parents=True, exist_ok=True)
    private = cache / "runner_ed25519"
    access = cache / "deploy_key_record.json"
    script = cache / "worker.py"
    log = Path(".cache/colab-monitor-logs") / f"{session}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not private.is_file():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(private)], check=True)
    cli = str(HOME_CLI)
    listing = output([cli, "sessions"])
    if not any(line.startswith(f"[{session}]") and ("A100" in line or "H100" in line)
               for line in listing.splitlines()):
        raise ValueError(f"Colab has not assigned H100/A100 to {session}")
    run = ssh_transport(private)
    include = "artifacts_archive/v30/**"
    if not resume or not access.is_file():
        prepare_worker(cli, session, script, access, branch, lfs_include=include, run_code=run)
    remote_args = ["-u", "-m", "training.colab_v31", "--branch", branch, "--usage-before", str(before), "--mode", mode]
    for folder in reserve_source:
        remote_args.extend(("--reserve-source", folder))
    run(cli, session, script, f"""
import os
import shutil
import subprocess
import sys
os.chdir({REMOTE_WORKSPACE!r})
if shutil.which("zstd") is None:
    subprocess.run(["apt-get", "-qq", "update"], check=True)
    subprocess.run(["apt-get", "-qq", "install", "-y", "zstd"], check=True)
subprocess.run(['git','pull','--ff-only'], check=True, env={{**os.environ,'GIT_LFS_SKIP_SMUDGE':'1'}})
subprocess.run(['git','lfs','pull','--include',{include!r}], check=True)
with subprocess.Popen([sys.executable,*{remote_args!r}], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, bufsize=1) as p:
    for line in p.stdout:
        print(line,end='',flush=True)
    sys.exit(p.wait())
""", log=log)
    # A failing SSH command is recoverable. On normal termination the durable
    # publish is done, so return the GPU before local LFS readback.
    subprocess.run([cli, "stop", "-s", session], check=True)
    after = balance(cli)
    write_json(cache / "usage.json", {"gpu_released": True, "before": before, "after": after,
                                      "consumed": round(before - after, 2), "session": session, "mode": mode})
    if access.is_file():
        key_id = json.loads(access.read_text())["deploy_key_id"]
        subprocess.run(["gh", "api", "-X", "DELETE", f"repos/{REPOSITORY}/keys/{key_id}"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=float, required=True)
    p.add_argument("--mode", choices=("unified", "teacher", "lora", "student"), default="unified")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reserve-source", action="append", default=[])
    launch(**vars(p.parse_args()))
