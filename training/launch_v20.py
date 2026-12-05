"""Provision and resume the isolated V2.0 Colab run without changing V1.1."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from training.archive import write_json
from training.launch_colab import (
    HOME_CLI, REMOTE_WORKSPACE, REPOSITORY, balance, output, prepare_worker, provision, remote_code,
)

INCLUDE = ",".join((
    "artifacts_archive/datasets/flow_v12_assets/**",
    "artifacts_archive/datasets/teacher_shards/**",
    "artifacts_archive/v20/**",
))


def launch(stage, resume=False):
    branch = output(["git", "branch", "--show-current"]).strip()
    match = re.fullmatch(r"runs/v20-([0-9]{8}T[0-9]{6}Z)", branch)
    if not match:
        raise ValueError(f"V2.0 requires its own run branch, got {branch}")
    session = f"pfwarp-v20-{match[1]}"
    work = Path(".cache") / session
    work.mkdir(parents=True, exist_ok=True)
    script = work / "worker.py"
    key_record = work / "deploy_key_record.json"
    log = Path(".cache/colab-monitor-logs") / f"{session}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    colab = str(HOME_CLI)
    if not resume:
        if key_record.exists():
            raise ValueError("This run already has a worker record. Use the existing assignment.")
        before = balance(colab)
        provision(colab, session, script, candidates=("H100", "A100"))
        try:
            prepare_worker(colab, session, script, key_record, branch, lfs_include=INCLUDE)
        except BaseException:
            if key_record.is_file():
                key_id = json.loads(key_record.read_text())["deploy_key_id"]
                subprocess.run(["gh", "api", "-X", "DELETE", f"repos/{REPOSITORY}/keys/{key_id}"], check=False)
            subprocess.run([colab, "stop", "-s", session], check=False)
            raise
        write_json(work / "usage.json", {"before": before})
    else:
        before = json.loads((work / "usage.json").read_text())["before"]
    command = [
        "-u", "-m", "training.colab_v20", "--stage", stage, "--branch", branch,
        "--usage-before", str(before),
    ]
    print(f"Colab {session} stage {stage} · log {log}", flush=True)
    remote_code(colab, session, script, f"""
import os
import subprocess
import sys
os.chdir({REMOTE_WORKSPACE!r})
subprocess.run(['git', 'pull', '--ff-only'], check=True,
               env={{**os.environ, 'GIT_LFS_SKIP_SMUDGE':'1'}})
subprocess.run(['git', 'lfs', 'pull', '--include', {INCLUDE!r}], check=True)
with subprocess.Popen([sys.executable, *{command!r}], stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1) as child:
    for line in child.stdout:
        print(line, end='', flush=True)
    if child.wait():
        raise subprocess.CalledProcessError(child.returncode, {command!r})
""", log=log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("teacher", "student"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    launch(args.stage, args.resume)
