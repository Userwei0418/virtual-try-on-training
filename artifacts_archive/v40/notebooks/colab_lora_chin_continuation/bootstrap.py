"""Restore the verified original optimizer and start the isolated close-up continuation."""
from hashlib import file_digest
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from zipfile import ZipFile

root = Path("/content/v40-m1-work")
plan = json.loads((root / "run-plan.json").read_text())
program = root / "program.zip"
code = root / "code"
with program.open("rb") as stream:
    if file_digest(stream, "sha256").hexdigest() != plan["program_sha256"]:
        raise ValueError("The close-up continuation program is not the verified local build")
with ZipFile(program) as bundle:
    bundle.extractall(code)
sys.path.insert(0, str(code))
from training.archive import sha256, verify, write_json
from training.colab_worker import open_job

os.chmod(root / "github_reader", 0o600)
source_state = runpy.run_path(str(root / "fetch-lfs-worker.py"))
checkout, environment = source_state["runtime_checkout"], source_state["env"]
relative = Path("artifacts_archive/v40/training_logs/milestone1/lora/snapshot-0032")
subprocess.run(["git", "lfs", "pull", "--include", relative.as_posix() + "/**", "--exclude", ""],
               cwd=checkout, env=environment, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "zstandard"], check=True)
from training.checkpoint_archive import restore

remote = checkout / relative
verify(remote, remote / "MANIFEST.json")
baseline_manifest = remote / "RESUME_MANIFEST.json"
if sha256(baseline_manifest) != plan["source_snapshot_manifest_sha256"]:
    raise ValueError("The original continuation manifest does not match the verified local copy")
resume = root / "resume"
resume.mkdir(exist_ok=True)
records = json.loads(baseline_manifest.read_text())["files"]
for name in records:
    path = resume / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if name == "checkpoints/fashn_fast_lora_resume.pt":
        if not path.is_file():
            restore(remote / "fashn_fast_lora_resume/checkpoint_chunks", path)
    else:
        shutil.copyfile(remote / name, path)
shutil.copyfile(baseline_manifest, resume / "MANIFEST.json")
verify(resume, resume / "MANIFEST.json")
inputs = Path("/content/v40-m1-input")
if sha256(inputs / "inputs.json") != plan["frozen_inputs_sha256"]:
    raise ValueError("The authorized frozen pair roster changed")
input_receipt = json.loads((root / "source-lfs-status.json").read_text())
input_receipt["optimizer_sha256"] = plan["source_optimizer_sha256"]
write_json(root / "lfs-transfer-status.json", input_receipt)

os.chdir(code)
run = open_job(root / "worker", [
    "-u", "-m", "training.milestone1_worker", "lora",
    "--inputs", str(inputs), "--workspace", str(code),
    "--output", str(root / "results"), "--input-sha256", plan["frozen_inputs_sha256"],
    "--resume-snapshot", str(resume), "--resume-sha256", plan["source_snapshot_manifest_sha256"],
    "--updates", str(plan["completion_updates"]), "--closeup-augmentation",
])
print(f"Started checkpointed close-up continuation in {run.name}", flush=True)
