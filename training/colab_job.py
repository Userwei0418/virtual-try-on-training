"""Run V1.1 distillation on Colab, with Git LFS checkpoints and streamed logs."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from training.archive import SEED, restore_sources, sha256, write_json
from training.hardware import gpu_profile
from training.repo_sync import ArchivePublisher, restore_teacher_shards, seal_teacher_pairs
from training.source_pool import validate_candidates

TEACHER_REPO = "https://github.com/fashn-AI/fashn-vton-1.5.git"
REVISION = "7c0f10af3f91ad4048fe9729c470a13ef905d25a"
NOTEBOOK = "notebooks/04_colab_v11_distill.ipynb"


class ConsoleLog:
    def __init__(self, console, archive_log):
        self.console = console
        self.archive_log = archive_log

    def write(self, line):
        self.archive_log.write(line)
        self.archive_log.flush()
        return self.console.write(line)

    def flush(self):
        self.console.flush()
        self.archive_log.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def run(command):
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, command)


def install_teacher(cache, weights):
    teacher = cache / "fashn-vton"
    if not teacher.is_dir():
        run(["git", "clone", "--quiet", TEACHER_REPO, str(teacher)])
    run(["git", "-C", str(teacher), "checkout", "--quiet", REVISION])
    os.environ.update(HF_HOME=str(cache / "huggingface"), TORCH_HOME=str(cache / "torch"),
                      HF_HUB_DISABLE_XET="1")
    run([sys.executable, "-m", "pip", "install", "-q", str(teacher), "mediapipe", "lpips",
         "scikit-image", "matplotlib", "zstandard", "safetensors"])
    manager = teacher / "scripts/download_weights.py"
    download = f"""import runpy
ns = runpy.run_path({str(manager)!r})
ns['download_tryon_model']({str(weights)!r})
ns['download_dwpose_models']({str(weights)!r})
"""
    run([sys.executable, "-c", download])
    return {file.relative_to(weights).as_posix(): {"bytes": file.stat().st_size, "sha256": sha256(file)}
            for file in sorted(weights.rglob("*")) if file.is_file()}


def notebook_receipt(archive, args, metrics):
    path = archive / NOTEBOOK
    notebook = json.loads(path.read_text())
    notebook["metadata"]["run"] = {"branch": args.push_branch, "gpu": metrics["gpu"],
                                   "seed": SEED, "elapsed_seconds": metrics.get("elapsed_seconds")}
    cell = notebook["cells"][1]
    cell["execution_count"] = 1
    cell["outputs"] = [{"output_type": "stream", "name": "stdout",
                        "text": [f"GPU {metrics['gpu']}\n", "Training console saved to training_logs/colab_console.log\n"]}]
    write_json(path, notebook)


def work(args):
    start = perf_counter()
    archive = args.archive.resolve()
    logs = archive / "training_logs"
    source = archive / "datasets/sources/v11_source_frames"
    cache = (Path.cwd() / ".cache/v11-colab").resolve()
    weights = cache / "fashn_weights"
    restore_sources(archive)
    validate_candidates(source, archive / "datasets/blind_test_6")
    # GPU preflight precedes FASHN package installation, so an unsuitable assignment exits early.
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    device = gpu_profile(gpu, torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))
    publisher = ArchivePublisher(archive, args.push_branch)
    weights.mkdir(exist_ok=True, parents=True)
    logs.mkdir(exist_ok=True, parents=True)
    snapshot = logs / "environment.json"
    environment = json.loads(snapshot.read_text()) if snapshot.is_file() else {}
    colab_run = {
        "gpu": gpu, "profile": device, "bf16_native": True,
        "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "teacher_revision": REVISION,
        "compute_units": {"before": args.usage_before, "after": None},
        "seed": SEED, "archive": str(archive), "run_branch": args.push_branch,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
    }
    environment.update(colab_run=colab_run)
    write_json(snapshot, environment)
    notebook_receipt(archive, args, colab_run)

    with (logs / "colab_console.log").open("a", encoding="utf-8") as log:
        console = ConsoleLog(sys.stdout, log)
        with redirect_stdout(console), redirect_stderr(console):
            print(f"GPU {gpu} with {colab_run['vram_gib']:.1f} GiB and native BF16", flush=True)
            colab_run["teacher_assets"] = install_teacher(cache, weights)
            write_json(snapshot, environment)
            from training.teacher_factory import stage1
            from training.train_student import train

            restore_teacher_shards(archive)
            teacher = argparse.Namespace(archive=archive, source=source, weights=weights,
                                         batch_size=None, compile=device != "L4")
            try:
                stage1(teacher, on_batch=lambda: publisher.publish("Archive completed Teacher batch"))
            except torch._dynamo.exc.BackendCompilerFailed:
                if not teacher.compile:
                    raise
                print("Compiler failed; resuming completed Teacher batches in eager BF16", flush=True)
                teacher.compile = False
                stage1(teacher, on_batch=lambda: publisher.publish("Archive completed Teacher batch"))
            seal_teacher_pairs(archive)
            publisher.publish("Seal Stage 1 dataset and QC")

            def epoch_snapshot(phase, epoch):
                if (phase == "A" and epoch == 15) or (phase == "B" and epoch % 10 == 0):
                    publisher.publish(f"Archive Phase {phase} epoch {epoch}")

            student = argparse.Namespace(archive=archive, batch_size=4 if device == "L4" else 6, workers=2)
            while True:
                try:
                    train(student, on_epoch=epoch_snapshot)
                    break
                except torch.OutOfMemoryError:
                    if student.batch_size == 1:
                        raise
                student.batch_size = max(1, student.batch_size // 2)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"CUDA memory pressure. Resuming Phase A/B from the last epoch with "
                      f"batch_size={student.batch_size}", flush=True)
            colab_run["elapsed_seconds"] = perf_counter() - start
            write_json(snapshot, environment)
            notebook_receipt(archive, args, colab_run)
    publisher.publish("Archive completed distillation and M5 export")
    print("Stage 1 and Stage 2 archived at", archive, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive"))
    parser.add_argument("--push-branch")
    parser.add_argument("--usage-before", type=float)
    work(parser.parse_args())
