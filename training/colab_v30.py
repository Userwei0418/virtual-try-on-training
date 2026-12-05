"""Run V3.0's top-up labels and two-stage student on an isolated Colab GPU."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from training.archive import SEED, read_lines, write_json
from training.archive_v30 import V30Publisher, restore
from training.colab_job import ConsoleLog, REVISION, install_teacher


def run(branch, usage_before, archive=Path("artifacts_archive/v30")):
    start = perf_counter()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Colab must expose native CUDA BF16")
    name = torch.cuda.get_device_name()
    gpu = next((device for device in ("H100", "A100") if device in name), None)
    if gpu is None:
        raise RuntimeError(f"The V3.0 specification requires H100/A100, got {name}")
    publisher = V30Publisher(archive, branch)
    logs = archive / "training_logs"
    logs.mkdir(parents=True, exist_ok=True)
    restore(archive)
    cache = Path(".cache/v30-colab").resolve()
    weights = cache / "fashn_weights"
    weights.mkdir(parents=True, exist_ok=True)
    env = {"gpu": name, "bf16_native": True, "cuda": torch.version.cuda, "torch": str(torch.__version__),
           "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2**30, "branch": branch, "seed": SEED,
           "compute_units": {"before": usage_before}, "teacher_revision": REVISION,
           "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                               "--format=csv,noheader"], text=True).strip()}
    write_json(logs / "environment.json", env)
    try:
        with (logs / "colab_console.log").open("a", encoding="utf-8") as durable:
            console = ConsoleLog(sys.stdout, durable)
            with redirect_stdout(console), redirect_stderr(console):
                print(f"V3.0 Colab {name} · BF16", flush=True)
                candidates = read_lines(archive / "datasets/topup_registry.jsonl")
                labeled_ids = {row["sample_id"] for row in read_lines(archive / "datasets/dataset_manifest.jsonl")}
                if any(row["sample_id"] not in labeled_ids for row in candidates):
                    env["teacher_assets"] = install_teacher(cache, weights)
                    write_json(logs / "environment.json", env)
                    from training.stage1_v30 import stage1
                    stage1(archive, weights, gpu, publisher.publish)
                publisher.publish("Seal V3.0 Stage 1 Teacher pairs and provenance")
                from training.train_student_v30 import PhaseAGateFailed, train

                def on_epoch(phase, epoch):
                    if (phase == "A" and epoch % 5 == 0) or (phase == "B" and epoch % 10 == 0):
                        publisher.publish(f"Archive V3.0 Phase {phase} epoch {epoch}")

                try:
                    print(f"V3.0 Stage 2 start · elapsed={(perf_counter() - start):.1f}s", flush=True)
                    train(archive, batch_size=6 if gpu == "H100" else 4, workers=2, on_epoch=on_epoch)
                except PhaseAGateFailed as error:
                    print(str(error), flush=True)
                    write_json(logs / "run_status.json", {"status": "phase_a_gate_failed", "message": str(error)})
                else:
                    write_json(logs / "run_status.json", {"status": "stage2_complete"})
    except Exception as error:
        write_json(logs / "run_status.json", {"status": "interrupted", "error": type(error).__name__, "message": str(error)})
        publisher.publish("Preserve V3.0 training and failure evidence")
        raise
    env["elapsed_seconds"] = perf_counter() - start
    write_json(logs / "environment.json", env)
    publisher.publish("Seal V3.0 Colab outputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--branch", required=True)
    p.add_argument("--usage-before", type=float, required=True)
    run(**vars(p.parse_args()))
