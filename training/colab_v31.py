"""Run approved V3.1 Teacher labeling and gated pretrained fine-tuning."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from training.archive import SEED, read_lines, write_json
from training.archive_v30 import V30Publisher, restore
from training.colab_job import ConsoleLog, REVISION, install_teacher
from training.hardware import cuda_amp_dtype, gpu_profile


def run(branch, usage_before, mode="unified", archive=Path("artifacts_archive/v30"), reserve_source=()):
    amp_dtype = cuda_amp_dtype()
    native_bf16 = amp_dtype == torch.bfloat16
    name = torch.cuda.get_device_name()
    teacher_gpu = gpu_profile(name, native_bf16) if mode in ("teacher", "unified") else None
    publisher = V30Publisher(archive, branch)
    restore(archive)
    logs = archive / "training_logs"
    logs.mkdir(exist_ok=True)
    cache = Path(".cache/v31-colab").resolve()
    weights = cache / "fashn_weights"
    weights.mkdir(parents=True, exist_ok=True)
    status_path = logs / "v31_run_status.json"
    env_path = logs / "environment_v31.json"
    facts = {"branch": branch, "hardware": name, "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
             "bf16_native": native_bf16, "amp_dtype": str(amp_dtype),
             "torch": str(torch.__version__), "cuda": torch.version.cuda,
             "compute_units_before": usage_before, "seed": SEED, "teacher_revision": REVISION,
             "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                "--format=csv,noheader"], text=True).strip()}
    t0 = perf_counter()
    try:
        with (logs / "v31_colab_console.log").open("a", encoding="utf-8") as durable:
            mirror = ConsoleLog(sys.stdout, durable)
            with redirect_stdout(mirror), redirect_stderr(mirror):
                write_json(env_path, facts)
                facts["teacher_assets"] = install_teacher(cache, weights)
                write_json(env_path, facts)
                if reserve_source:
                    from training.merge_v31_reserve import merge
                    from training.pack_curated_v31 import seal
                    for folder in reserve_source:
                        summary = folder / "datasets/open_images_train_summary.json"
                        if not summary.is_file():
                            raise ValueError(f"The requested photo intake has not finished: {folder}")
                    expanded = merge(archive, reserve_source, dry_run=False)
                    if expanded["reserve_candidates"]:
                        seal(archive, "train", 200, partial=False)
                        publisher.publish("Archive additional licensed real-person source pairs")
                if mode in ("teacher", "unified"):
                    from training.teacher_v31 import label
                    label(archive, weights, teacher_gpu, publisher)
                if mode in ("lora", "stage2", "unified"):
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    from training.distill_fashn_lora import train as lora_train
                    lora_train(archive, weights, publisher.publish)
                if mode in ("student", "stage2", "unified"):
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    from training.train_student_v31 import train
                    batch_size = 5 if facts["vram_gib"] >= 70 else 3 if facts["vram_gib"] >= 30 else 2
                    train(archive, publisher, batch_size=batch_size)
                write_json(status_path, {"status": "complete", "mode": mode})
    except Exception as error:
        write_json(status_path, {"status": "interrupted", "mode": mode, "type": type(error).__name__, "message": str(error)})
        publisher.publish("Archive V3.1 partial runtime evidence")
        raise
    facts["elapsed_seconds"] = perf_counter() - t0
    write_json(env_path, facts)
    publisher.publish("Seal V3.1 Colab results")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--branch", required=True)
    p.add_argument("--usage-before", required=True, type=float)
    p.add_argument("--mode", choices=("teacher", "lora", "student", "stage2", "unified"), default="unified")
    p.add_argument("--reserve-source", type=Path, action="append", default=[])
    run(**vars(p.parse_args()))
