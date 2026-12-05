"""Run the isolated V2.0 Teacher and student stages on H100/A100 Colab."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import gc
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from training.archive import SEED, write_json
from training.colab_job import ConsoleLog, REVISION, install_teacher
from training.hardware import gpu_profile
from training.repo_sync import ArchivePublisher, restore_teacher_shards, seal_teacher_pairs


def work(stage, branch, usage_before, root=Path("artifacts_archive")):
    name = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    gpu = gpu_profile(name, torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))
    if gpu not in ("H100", "A100"):
        raise ValueError(f"V2.0 requires an H100 or A100, received {gpu}")
    archive = root / "v20"
    cache = Path(".cache/v20-colab").resolve()
    weights = cache / "fashn_weights"
    publisher = ArchivePublisher(archive, branch)
    logs = archive / "training_logs"
    logs.mkdir(parents=True, exist_ok=True)
    snapshot = logs / "environment.json"
    facts = json.loads(snapshot.read_text()) if snapshot.is_file() else {
        "gpu": name, "bf16_native": True, "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "teacher_revision": REVISION,
        "compute_units": {"before": usage_before}, "seed": SEED, "branch": branch,
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                           "--format=csv,noheader"], text=True).strip(),
    }
    start = perf_counter()
    write_json(snapshot, facts)
    with (logs / "colab_console.log").open("a", encoding="utf-8") as durable:
        console = ConsoleLog(sys.stdout, durable)
        with redirect_stdout(console), redirect_stderr(console):
            print(f"V2.0 {stage} · {name} · BF16 and {facts['vram_gib']:.1f} GiB", flush=True)
            if stage == "teacher":
                weights.mkdir(parents=True, exist_ok=True)
                facts["teacher_assets"] = install_teacher(cache, weights)
                write_json(snapshot, facts)
            restore_teacher_shards(root)
            restore_teacher_shards(archive)
            if stage == "teacher":
                from training.teacher_v20 import stage1
                stage1(root, archive, weights, gpu, publisher)
                seal_teacher_pairs(archive)
            else:
                from training.train_student_v20 import train
                if not (logs / "teacher_v20_summary.json").is_file():
                    raise ValueError("The V2.0 Teacher dataset must be sealed first")

                def checkpoint(phase, epoch):
                    if (phase == "A" and epoch % 5 == 0) or (phase == "B" and (epoch % 10 == 0 or epoch == 65)):
                        publisher.publish(f"Archive V2.0 Phase {phase} epoch {epoch}")

                batch = 8 if gpu == "H100" else 6
                while True:
                    try:
                        train(archive, batch_size=batch, workers=3, on_epoch=checkpoint)
                        break
                    except torch.OutOfMemoryError:
                        if batch == 1:
                            raise
                    batch = max(1, batch // 2)
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"V2.0 resumed following CUDA memory pressure at batch={batch}", flush=True)
            facts[f"{stage}_elapsed_seconds"] = perf_counter() - start
            write_json(snapshot, facts)
    publisher.publish(f"Seal V2.0 {stage} stage")
    print(f"V2.0 {stage} stage archived at {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("teacher", "student"))
    parser.add_argument("--branch", required=True)
    parser.add_argument("--usage-before", type=float)
    work(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
