"""Provision and monitor a V1.1 run using the official Colab CLI."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from training.archive import inventory, verify, write_json
from training.hardware import GPU_ALLOWLIST
from training.source_pool import validate_candidates

REPOSITORY = "Userwei0418/virtual-try-on-training"
REMOTE_WORKSPACE = "/content/virtual-try-on-training"
HOME_CLI = Path.home() / ".local/bin/colab"


def output(command):
    return subprocess.check_output(command, text=True)


def balance(colab):
    usage = output([colab, "usage"])
    found = re.search(r"Current balance:\s+([\d,.]+) compute units", usage)
    if not found:
        raise ValueError(f"Colab returned an unexpected usage response: {usage}")
    return float(found[1].replace(",", ""))


def remote_code(colab, session, script, code, log=None):
    script.write_text(code)
    command = [colab, "exec", "-s", session, "--timeout", "0", "-f", str(script)]
    if log is None:
        return output(command)
    with log.open("a", encoding="utf-8") as stream:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as child:
            for line in child.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, command)


def provision(colab, session, script, candidates=GPU_ALLOWLIST):
    for expected in candidates:
        print(f"Requesting Colab {expected}", flush=True)
        request = subprocess.run([colab, "new", "-s", session, "--gpu", expected])
        if request.returncode:
            continue
        probe = remote_code(colab, session, script, """
import torch
import json
cuda = torch.cuda.is_available()
print('VTON_GPU=' + json.dumps({'name': torch.cuda.get_device_name() if cuda else 'CPU',
      'bf16': cuda and torch.cuda.is_bf16_supported(including_emulation=False)}))
""")
        device = next(json.loads(line.split("VTON_GPU=", 1)[1]) for line in probe.splitlines()
                      if line.startswith("VTON_GPU="))
        if device["bf16"] and any(gpu in device["name"] for gpu in candidates):
            print(f"Assigned {device['name']} with native BF16", flush=True)
            return
        subprocess.run([colab, "stop", "-s", session], check=True)
    raise RuntimeError(f"Colab had no supported assignment among {candidates}")


def prepare_worker(colab, session, script, key_record, branch, lfs_include=None, run_code=remote_code):
    # Only the public half of the deploy key leaves the VM.
    public = run_code(colab, session, script, """
from pathlib import Path
import subprocess
key = Path.home() / '.ssh/pfwarp-v11-deploy'
key.parent.mkdir(mode=0o700, exist_ok=True)
if not key.exists():
    subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',str(key)],check=True)
print(key.with_suffix('.pub').read_text().strip())
""")
    public_key = next(line for line in public.splitlines() if line.startswith("ssh-ed25519 "))
    result = output(["gh", "api", "-X", "POST", f"repos/{REPOSITORY}/keys",
                     "-f", f"title=Colab {session}", "-f", f"key={public_key}", "-F", "read_only=false",
                     "--jq", ".id"])
    key_id = int(result)
    write_json(key_record, {"deploy_key_id": key_id, "session": session, "branch": branch})
    metadata = json.loads(output(["gh", "api", "meta"]))
    host_key = next(key for key in metadata["ssh_keys"] if key.startswith("ssh-ed25519 "))
    run_code(colab, session, script, f"""
from pathlib import Path
import os, shlex, shutil, subprocess
ssh = Path.home() / '.ssh'
known_hosts = ssh / 'pfwarp-v11-github-hosts'
known_hosts.write_text({'[ssh.github.com]:443 ' + host_key + chr(10)!r})
key = ssh / 'pfwarp-v11-deploy'
ssh_command = 'ssh -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o BatchMode=yes '
ssh_command += f'-i {{shlex.quote(str(key))}} -o UserKnownHostsFile={{shlex.quote(str(known_hosts))}}'
os.environ.update(GIT_SSH_COMMAND=ssh_command, GIT_TERMINAL_PROMPT='0')
if not shutil.which('git-lfs'):
    subprocess.run(['apt-get','-qq','update'],check=True)
    subprocess.run(['apt-get','-qq','install','-y','git-lfs'],check=True)
workspace = {REMOTE_WORKSPACE!r}
branch = {branch!r}
origin = {'ssh://git@ssh.github.com:443/' + REPOSITORY + '.git'!r}
if not Path(workspace).exists():
    subprocess.run(['git','clone','--branch',branch,'--single-branch',origin,workspace],
                   env={{**os.environ,'GIT_LFS_SKIP_SMUDGE':'1'}},check=True)
os.chdir(workspace)
subprocess.run(['git','lfs','install','--local'],check=True)
include = {lfs_include!r}
subprocess.run(['git','lfs','pull'] + (['--include', include] if include else []),check=True)
subprocess.run(['git','config','--local','core.sshCommand',ssh_command],check=True)
subprocess.run(['git','config','--local','user.name','Virtual Try-On Colab'],check=True)
subprocess.run(['git','config','--local','user.email','colab-training@users.noreply.github.com'],check=True)
""")
    return key_id


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", help="An existing runs/v11-* branch")
    args = parser.parse_args()
    colab = shutil.which("colab") or str(HOME_CLI)
    archive = Path("artifacts_archive")
    validate_candidates(archive / "datasets/sources/v11_source_frames", archive / "datasets/blind_test_6")
    if output(["git", "status", "--porcelain"]).strip():
        raise RuntimeError("Commit the validated source pool and V1.1 code before allocating GPU time")
    if output(["git", "remote", "get-url", "origin"]).strip() != f"https://github.com/{REPOSITORY}.git":
        raise ValueError("Unexpected training origin")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    branch = args.resume or f"runs/v11-{run_id}"
    if not re.fullmatch(r"runs/v11-[a-zA-Z0-9-]+", branch):
        raise ValueError(f"Use a V1.1 run branch, got {branch}")
    if args.resume is None:
        subprocess.run(["git", "push", "origin", f"HEAD:refs/heads/{branch}"], check=True)
    session = f"pfwarp-v11-{run_id}"
    work = Path(".cache") / session
    work.mkdir(parents=True)
    monitor_logs = Path(".cache/colab-monitor-logs")
    monitor_logs.mkdir(exist_ok=True)
    log = monitor_logs / f"{session}.log"
    script = work / "worker.py"
    before = balance(colab)
    print(f"Colab balance before allocation: {before:.2f} compute units", flush=True)
    provision(colab, session, script)
    key_record = work / "deploy_key_record.json"
    try:
        key_id = prepare_worker(colab, session, script, key_record, branch)
    except (subprocess.CalledProcessError, StopIteration):
        if key_record.is_file():
            key_id = json.loads(key_record.read_text())["deploy_key_id"]
            subprocess.run(["gh", "api", "-X", "DELETE", f"repos/{REPOSITORY}/keys/{key_id}"], check=False)
        subprocess.run([colab, "stop", "-s", session], check=False)
        raise
    command = ["python", "-u", "-m", "training.colab_job", "--push-branch", branch,
               "--usage-before", str(before)]
    print(f"Local monitor log: {log.resolve()}", flush=True)
    remote_code(colab, session, script, f"""
import subprocess
import sys
command = {command!r}
command[0] = sys.executable
with subprocess.Popen(command, cwd={REMOTE_WORKSPACE!r}, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1) as program:
    for line in program.stdout:
        print(line, end='', flush=True)
    if program.wait():
        raise subprocess.CalledProcessError(program.returncode, command)
""", log=log)

    after = balance(colab)
    subprocess.run(["git", "fetch", "origin", branch], check=True)
    subprocess.run(["git", "merge", "--ff-only", "FETCH_HEAD"], check=True)
    subprocess.run(["git", "lfs", "pull"], check=True)
    subprocess.run(["git", "lfs", "fsck", "--objects", "HEAD"], check=True)
    subprocess.run([sys.executable, "-m", "training.repo_sync"], check=True)
    environment = archive / "training_logs/environment.json"
    verification = archive / "training_logs/github_verification.json"
    receipt = json.loads(environment.read_text())
    receipt["colab_run"]["compute_units"]["after"] = after
    write_json(environment, receipt)
    files = len(inventory(archive)["files"]) + int(not verification.exists())
    write_json(verification, {"sha256_verified": True, "file_count": files, "branch": branch,
                              "training_commit": output(["git", "rev-parse", "HEAD"]).strip()})
    write_json(archive / "MANIFEST.json", inventory(archive))
    verify(archive, archive / "MANIFEST.json")
    subprocess.run(["git", "add", str(environment), str(verification), str(archive / "MANIFEST.json")], check=True)
    subprocess.run(["git", "commit", "-m", "Record post-training Colab usage"], check=True)
    subprocess.run(["git", "push", "origin", f"HEAD:refs/heads/{branch}"], check=True)
    subprocess.run([colab, "stop", "-s", session], check=True)
    subprocess.run(["gh", "api", "-X", "DELETE", f"repos/{REPOSITORY}/keys/{key_id}"], check=True)
    print(f"Verified run {branch}; balance after training: {after:.2f} compute units", flush=True)


if __name__ == "__main__":
    launch()
