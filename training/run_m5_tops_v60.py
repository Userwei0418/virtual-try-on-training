"""Run the single-GPU overnight Teacher and four staged BF16 checkpoints."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from training.archive import read_lines, sha256, write_json


EVAL_SIZES = ("native", "serving")
DEVICE_ENV = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}


def pending_teacher(pid):
    if pid is None:
        return False
    result = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True)
    return result.returncode == 0 and "training.label_m5_v60 --mode label" in result.stdout


def summarize(output, total):
    by_canvas = {canvas: json.loads((output / "baseline" / canvas / "metrics.json").read_text())["aggregate_median"]
                 for canvas in EVAL_SIZES}
    comparison = []
    for update in range(100, total+1, 100):
        target = output / "dev" / f"update-{update:04d}"
        paths = [target / canvas / "metrics.json" for canvas in EVAL_SIZES]
        if not all(path.is_file() for path in paths):
            continue
        receipts = {canvas: json.loads(path.read_text()) for canvas, path in zip(EVAL_SIZES, paths, strict=True)}
        if any(not item["complete"] or item["aggregate_median"]["count"] != 18 for item in receipts.values()):
            continue
        aggregates = {canvas: item["aggregate_median"] for canvas, item in receipts.items()}
        clears = {}
        for canvas, row in aggregates.items():
            base = by_canvas[canvas]
            clears[canvas] = {"lpips_improved": row["lpips"] < base["lpips"],
                "garment_color_improved": row["garment_delta_e"] is not None and base["garment_delta_e"] is not None
                    and row["garment_delta_e"] < base["garment_delta_e"]}
        comparison.append({"update": update, "aggregate_median": aggregates, "checks": clears,
            "eligible_for_visual_review": all(clears["native"].values())})
    four_step = json.loads((output / "baseline" / "native-4step" / "metrics.json").read_text())["aggregate_median"]
    write_json(output / "dev-comparison.json", {"baseline": by_canvas, "native_four_step": four_step,
        "complete_checkpoints": len(comparison), "checkpoints": comparison})
    return comparison


def training_curves(output, compared):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    updates = []
    for directory in sorted((output / "checkpoints").glob("update-*")):
        if not (directory / "checkpoint.json").is_file():
            continue
        milestone = int(directory.name.split("-")[-1])
        for log in reversed(sorted(directory.glob("metrics-*.jsonl"))):
            steps = read_lines(log)
            if [row["update"] for row in steps] == list(range(milestone-99, milestone+1)):
                updates += steps
                break
    if not updates:
        return
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    for size, label, color in (((576, 384), "576×384", "#2678a7"), ((864, 576), "864×576", "#b95428")):
        subset = [row for row in updates if tuple(row["shape_hw"]) == size]
        axes[0].scatter([row["update"] for row in subset], [row["loss"] for row in subset], s=9, alpha=.65, label=label, color=color)
    axes[0].set(ylabel="Objective loss", xlabel="Optimizer update")
    metrics = json.loads((output / "dev-comparison.json").read_text())
    baseline = metrics["baseline"]
    for canvas, color in (("native", "#b95428"), ("serving", "#2678a7")):
        values = [baseline[canvas]["lpips"], *[row["aggregate_median"][canvas]["lpips"] for row in compared]]
        axes[1].plot([0, *[row["update"] for row in compared]], values, "o-", label=canvas, color=color)
    axes[1].set(ylabel="Median dev-18 LPIPS", xlabel="Optimizer update")
    axes[1].axhline(metrics["native_four_step"]["lpips"], color="#6e777c", linestyle="--", label="Native 4-step baseline")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    figure.savefig(output / "loss-curves.png", dpi=155)
    plt.close(figure)


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    log_root = args.logs
    log_root.mkdir(parents=True, exist_ok=True)
    status_path = output / "pipeline-status.json"

    def status(phase, **fields):
        write_json(status_path, {"phase": phase, "updated_utc": datetime.now(timezone.utc).isoformat(), **fields})

    def phase(module, phase_name, *parameters):
        status(phase_name)
        command = [sys.executable, "-u", "-m", module] + [str(item) for item in parameters]
        with (log_root / f"{phase_name}.log").open("ab", buffering=0) as file:
            subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, env=DEVICE_ENV, check=True)

    def restore_baseline():
        phase("engine.restart_m5_tops_v60", "restore_step1250", "--output", output / "release",
              "--logs", log_root / "release")

    with (log_root / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status("waiting_for_active_teacher" if pending_teacher(args.teacher_pid) else "teacher_preflight")
            while pending_teacher(args.teacher_pid):
                sleep(5)
            population = read_lines(output / "candidates.jsonl")
            progress = output / "teacher-progress.json"
            attempted = json.loads(progress.read_text())["attempted"] if progress.is_file() else 0
            if not args.reviewed_only and attempted != len(population):
                phase("training.label_m5_v60", "teacher_resume", "--output", output, "--mode", "label")
            if not args.reviewed_only:
                phase("training.label_m5_v60", "teacher_sheets", "--output", output, "--mode", "sheets")
            phase("training.label_m5_v60", "teacher_acceptance", "--output", output, "--mode", "review")
            approval = json.loads((output / "acceptance.json").read_text())
            if not approval["ready_for_training"]:
                restore_baseline()
                status("teacher_pair_floor_missed", accepted=approval["accepted"], required=approval["min_train_pairs"])
                return
            for update in range(100, args.total+1, 100):
                checkpoint = output / "checkpoints" / f"update-{update:04d}"
                if not (checkpoint / "checkpoint.json").is_file():
                    phase("training.train_m5_v60", f"train_{update:04d}", "--labels", output,
                          "--output", output / "checkpoints", "--total", args.total, "--until", update)
                state = json.loads((checkpoint / "checkpoint.json").read_text())
                ema = checkpoint / "ema.safetensors"
                if sha256(ema) != state["files"][ema.name]:
                    raise ValueError(f"Checkpoint EMA hash changed: {ema}")
                if update == 100:
                    for canvas in EVAL_SIZES:
                        phase("training.eval_m5_tops_v60", f"baseline_{canvas}", "--canvas", canvas,
                              "--output", output / "baseline" / canvas)
                    phase("training.eval_m5_tops_v60", "baseline_native_4step", "--canvas", "native", "--steps", 4,
                          "--output", output / "baseline" / "native-4step")
                for canvas in EVAL_SIZES:
                    phase("training.eval_m5_tops_v60", f"dev_{update:04d}_{canvas}", "--canvas", canvas,
                          "--adapter", ema, "--output", output / "dev" / f"update-{update:04d}" / canvas)
                compared = summarize(output, args.total)
                training_curves(output, compared)
            candidates = [row["update"] for row in compared if row["eligible_for_visual_review"]]
            restored = not candidates and not args.reviewed_only
            if restored:
                restore_baseline()
            status("dev_complete", accepted=approval["accepted"], optimizer_updates=args.total,
                   candidates_for_visual_review=candidates, step1250_restored=restored)
        except BaseException as error:
            prior = json.loads(status_path.read_text())["phase"] if status_path.is_file() else "preflight"
            status("failed", failed_phase=prior, failure=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--logs", type=Path, required=True)
    cli.add_argument("--teacher-pid", type=int)
    cli.add_argument("--reviewed-only", action="store_true", help="Train on the reviewed manifest without rendering unread candidates")
    cli.add_argument("--total", type=int, choices=(400, 500), default=400)
    run(cli.parse_args())
