"""Paired native four-step schedule diagnostics on validation data only."""
import argparse
from pathlib import Path
from time import perf_counter

import lpips
from PIL import Image
import torch
from torch.utils.data import Subset

from training.archive import sha256, write_json
from training.distill_fashn_lora import DeterministicPairs, load_lora, validate
from training.fashn_v15 import FashnV15


def validation_subset(dataset):
    groups = set()
    indices = []
    tagged = sorted(enumerate(dataset.rows[:24]), key=lambda item: item[1]["original_sha256"])
    for offset, example in tagged:
        if example["job_id"] in groups:
            continue
        groups.add(example["job_id"])
        indices.append(offset)
        if len(indices) == 8:
            return indices
    raise ValueError("The frozen validation set lacks eight independent pilot groups")


def run(adapter, output, full, remaining, shift):
    torch.set_num_threads(2)
    with Image.open("dist/assets/field-tee-photo.png") as raw:
        garment = Image.new("RGB", raw.size, "white")
        garment.paste(raw, mask=raw.getchannel("A"))
    runtime = FashnV15(Path(".cache/v4-fashn-weights"), garment, "mps",
                       source=".cache/fashn-src/src/fashn_vton", load_pose_detector=False)
    settings = load_lora(runtime.core, adapter, merge=True)
    archive = Path(".cache/v40-milestone1/student-local-preflight/artifacts_archive/v30")
    holdout = DeterministicPairs(archive, "val")
    if len(holdout) != 55:
        raise ValueError("The frozen validation pool does not contain 55 authorized pairs")
    if full or remaining:
        selection = list(range(24 if remaining else 0, len(holdout)))
        values = (1.5, 1.65)
    else:
        selection = validation_subset(holdout)
        values = (1.5, 1.35, 1.65)
    if shift:
        values = tuple(shift)
    dataset = Subset(holdout, selection)
    measure = lpips.LPIPS(net="alex").eval().requires_grad_(False).to(runtime.device)
    original = runtime.utils.get_rf_schedule
    receipt = {"adapter_sha256": sha256(adapter), "training_step": int(settings["training_weight_step"]),
               "source": "frozen validation pool", "full_holdout": full, "remaining_after_probe": remaining,
               "guidance": 1.,
               "pairs": [holdout.rows[index]["original_sha256"] for index in selection], "scores": {}}
    try:
        for value in values:
            runtime.utils.get_rf_schedule = lambda num_steps, mu, reverse=True: original(num_steps, value, reverse)
            start = perf_counter()
            score = validate(runtime, dataset, measure, 4)
            receipt["scores"][str(value)] = {**score, "elapsed_seconds": perf_counter() - start}
            write_json(output, receipt)
            print(value, receipt["scores"][str(value)], flush=True)
    finally:
        runtime.utils.get_rf_schedule = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--full", action="store_true")
    selection.add_argument("--remaining", action="store_true")
    parser.add_argument("--shift", action="append", type=float)
    run(**vars(parser.parse_args()))
