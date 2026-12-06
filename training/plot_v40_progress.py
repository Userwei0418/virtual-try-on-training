"""Plot the archived Fast-LoRA and V3.1 Stage 2 training histories."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from training.archive import read_lines


def plot_lora(axes, snapshots):
    logs = sorted(snapshots.glob("snapshot-*/training_logs"))
    if not logs:
        raise ValueError("No verified Fast-LoRA snapshots were supplied")
    updates = [row for row in read_lines(logs[-1] / "fashn_fast_lora_metrics.jsonl")
               if row.get("event") == "step" and row.get("optimizer_updated") is True]
    axes[0].set_title("Fast-LoRA training loss · median per 25 updates")
    for key, label in (("reflow", "Reflow"), ("unrolled", "Unrolled image loss")):
        batches = [updates[i:i + 25] for i in range(0, len(updates), 25)]
        values = [[item[key] for item in chunk if item.get(key) is not None] for chunk in batches]
        series = [(chunk[-1]["step"], np.median(samples)) for chunk, samples in zip(batches, values, strict=True)
                  if samples]
        if series:
            axes[0].plot(*zip(*series, strict=True), label=label)
    axes[0].set_yscale("log")
    axes[0].legend()

    validation = {}
    for path in snapshots.glob("snapshot-*/training_logs/fashn_fast_lora_validation.json"):
        receipt = json.loads(path.read_text())
        if receipt["step"] in validation and receipt != validation[receipt["step"]]:
            raise ValueError(f"Conflicting validation receipts for update {receipt['step']}")
        validation[receipt["step"]] = receipt
    for steps, label in ((3, "3 diffusion steps"), (4, "4 diffusion steps")):
        entries = [(update, metrics) for update, receipt in sorted(validation.items())
                   for metrics in receipt["evaluations"]
                   if metrics["steps"] == steps and "weight_step" not in metrics]
        if entries:
            for axis, name in zip(axes[1:], ("psnr", "ssim", "lpips"), strict=True):
                axis.plot([update for update, _ in entries], [metrics[name] for _, metrics in entries],
                          marker="o", label=label)
    format_scores(axes[1:], (28.5, .92, .055))


def plot_student(axes, history):
    epochs = [row for row in read_lines(history) if row.get("event") == "epoch"]
    if [row["epoch"] for row in epochs] != list(range(1, len(epochs) + 1)):
        raise ValueError("Student history does not contain consecutive completed epochs")
    axes[0].set_title("V3.1 training loss · epoch mean")
    steps = [row["epoch"] for row in epochs]
    axes[0].plot(steps, [row["mean_loss"] for row in epochs], marker="o")
    for shape, label in (("portrait", "Portrait 2:3"), ("closeup", "Close-up 16:9")):
        for axis, name in zip(axes[1:], ("psnr", "ssim", "lpips"), strict=True):
            axis.plot(steps, [row["validation"][shape][name] for row in epochs], marker="o", label=label)
    format_scores(axes[1:], (26.8, .905, .085))


def format_scores(axes, thresholds):
    for axis, name, limit in zip(axes, ("Validation PSNR (dB)", "Validation SSIM", "Validation LPIPS"),
                                thresholds, strict=True):
        axis.axhline(limit, color="0.5", linestyle="--", linewidth=1, label="Release threshold")
        axis.set_title(name)
        axis.legend(fontsize=8)


def run(lora_snapshots, output, student_history=None):
    rows = 2 if student_history else 1
    figure, axes = plt.subplots(rows, 4, figsize=(16, 3.5 * rows), squeeze=False, layout="constrained")
    plot_lora(axes[0], lora_snapshots)
    if student_history:
        plot_student(axes[1], student_history)
    for index, row in enumerate(axes):
        for axis in row:
            axis.set_xlabel("Optimizer update" if index == 0 else "Epoch")
            axis.grid(alpha=.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lora_snapshots", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--student-history", type=Path)
    run(**vars(parser.parse_args()))
