"""Run either Milestone 1 trainer on one immutable, checksum-verified input snapshot."""
import argparse
from errno import EXDEV
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
from time import monotonic, sleep

from training.archive import read_lines, sha256, verify, write_json


def install():
    packages = {"lpips": "lpips", "skimage": "scikit-image", "safetensors": "safetensors",
                "zstandard": "zstandard", "mediapipe": "mediapipe", "onnxruntime": "onnxruntime",
                "einops": "einops", "huggingface_hub": "huggingface-hub"}
    missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def wait_for(path, deadline, size=None):
    while not path.is_file() or (size is not None and path.stat().st_size != size):
        if monotonic() >= deadline:
            raise TimeoutError(f"Missing input: {path.name}")
        sleep(5)


def extract(inputs, workspace, expected_index):
    import zstandard

    deadline = monotonic() + 45 * 60
    manifest = inputs / "inputs.json"
    wait_for(manifest, deadline)
    if sha256(manifest) != expected_index:
        raise ValueError("Milestone 1 input index digest mismatch")
    run = json.loads(manifest.read_text())
    received = set()
    for name, expected in run["files"].items():
        source = inputs / name
        wait_for(source, deadline, expected["bytes"])
        if sha256(source) != expected["sha256"]:
            raise ValueError(f"Dataset package differs from its SHA-256: {name}")
        with source.open("rb") as stream, zstandard.ZstdDecompressor().stream_reader(stream) as payload:
            with tarfile.open(fileobj=payload, mode="r|") as bundle:
                for entry in bundle:
                    relative = PurePosixPath(entry.name)
                    if (not entry.isfile() or relative.is_absolute() or ".." in relative.parts
                            or entry.name not in run["members"] or entry.name in received):
                        raise ValueError(f"Unexpected file in dataset package: {entry.name}")
                    destination = workspace / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("wb") as target:
                        shutil.copyfileobj(bundle.extractfile(entry), target)
                    if sha256(destination) != run["members"][entry.name]:
                        raise ValueError(f"Input file checksum mismatch: {entry.name}")
                    received.add(entry.name)
    if received != run["members"].keys():
        raise ValueError("Snapshot is missing expected inputs")
    enforce_approved_roster(workspace, received, run)
    return {name: run[name] for name in ("train_real", "val_real", "train_rescued_flow", "canonical_manifest_sha256")}


def enforce_approved_roster(workspace, members, expected):
    relative_archive = Path("artifacts_archive/v30")
    archive = workspace / relative_archive
    roster = read_lines(archive / "datasets/dataset_manifest_v31_real.jsonl")
    excluded = []
    included = {"train": set(), "val": set()}
    for row in roster:
        if not row["accepted"] or row["source_kind"] != "licensed_photo":
            continue
        pair = relative_archive / row["pair"]
        required = {(pair / name).as_posix() for name in
                    (row["person_name"], "teacher.png", "fashn_pose.png", "pose33.npy", "parse6.npz",
                     "fabric.png", "hull.png", "fg.png", "erase.png", "logo.png")}
        if required <= members:
            included[row["split"]].add(row["original_sha256"])
        elif required & members:
            raise ValueError(f"Incomplete verified pair: {row['sample_id']}")
        else:
            excluded.append({"sample_id": row["sample_id"], "rejected": True, "source": "frozen_snapshot"})
    if any(len(included[split]) != expected[f"{split}_real"] for split in included):
        raise ValueError("Frozen training and validation counts do not match the input receipt")
    (archive / "datasets/v40_teacher_clothing_review.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in excluded))


class Snapshots:
    def __init__(self, archive, output):
        self.archive, self.output = archive, output
        self.index = 0
        self.periodic_checkpoints = set()
        output.mkdir(parents=True, exist_ok=True)

    def publish(self, message):
        self.index += 1
        destination = self.output / f"snapshot-{self.index:04d}"
        destination.mkdir()
        files = {}
        for name in ("checkpoints", "training_logs", "evaluations/convergence_v31",
                     "evaluations/preflight"):
            for source in (self.archive / name).glob("*"):
                if not source.is_file() or source.suffix == ".tmp":
                    continue
                relative = source.relative_to(self.archive)
                periodic = name == "checkpoints" and source.name.startswith("v31_epoch_")
                if periodic and relative in self.periodic_checkpoints:
                    continue
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if name == "checkpoints":
                    try:
                        target.hardlink_to(source)
                    except OSError as error:
                        if error.errno != EXDEV:
                            raise
                        shutil.copyfile(source, target)
                else:
                    shutil.copyfile(source, target)
                files[relative.as_posix()] = {"bytes": target.stat().st_size, "sha256": sha256(target)}
                if periodic:
                    self.periodic_checkpoints.add(relative)
        semantic_bundle = Path("datasets/v31_flow_semantic.tar.zst")
        if self.index == 1 and (self.archive / semantic_bundle).is_file():
            target = destination / semantic_bundle
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.archive / semantic_bundle, target)
            files[semantic_bundle.as_posix()] = {"bytes": target.stat().st_size, "sha256": sha256(target)}
        write_json(destination / "MANIFEST.json", {"message": message, "files": files})
        write_json(self.output / "latest.json", {"snapshot": self.index, "message": message})
        print(message, flush=True)


def restore_checkpoint(snapshot, archive, input_sha256, mode, expected_manifest_sha256):
    manifest = snapshot / "MANIFEST.json"
    if sha256(manifest) != expected_manifest_sha256:
        raise ValueError("Previous training checkpoint manifest changed")
    verify(snapshot, manifest)
    environment = json.loads((snapshot / "training_logs/m1_training_environment.json").read_text())
    if environment["mode"] != mode or environment["inputs_sha256"] != input_sha256:
        raise ValueError("Previous checkpoint belongs to a different trainer or dataset")
    for name in ("checkpoints", "training_logs", "evaluations/preflight"):
        for source in (snapshot / name).glob("*"):
            if source.is_file():
                destination = archive / source.relative_to(snapshot)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)


def run(mode, inputs, workspace, output, input_sha256, updates, epochs, until_epoch,
        resume_snapshot=None, resume_sha256=None, closeup_augmentation=False):
    if closeup_augmentation and mode != "lora":
        raise ValueError("Fast-LoRA close-up augmentation requires the LoRA trainer")
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="1")
    install()
    import torch
    from training.hardware import cuda_amp_dtype

    precision = cuda_amp_dtype()
    print("Stage 2", mode, torch.cuda.device_count(), torch.cuda.get_device_name(), precision, flush=True)
    workspace.mkdir(parents=True, exist_ok=True)
    os.chdir(workspace)
    archive = workspace / "artifacts_archive/v30"
    logs = archive / "training_logs"
    logs.mkdir(parents=True, exist_ok=True)
    publisher = Snapshots(archive, output)
    try:
        weights = None
        if mode == "lora":
            from training.kaggle_teacher_v31 import setup_assets

            weights, source = setup_assets(workspace)
            sys.path.insert(0, str(source.parent))
        dataset = extract(inputs, workspace, input_sha256)
        if resume_snapshot is not None:
            restore_checkpoint(resume_snapshot, archive, input_sha256, mode, resume_sha256)
        write_json(logs / "m1_training_environment.json", {"mode": mode, "gpus": [torch.cuda.get_device_name(i)
                   for i in range(torch.cuda.device_count())], "amp_dtype": str(precision), "torch": str(torch.__version__),
                   "cuda": torch.version.cuda, "inputs_sha256": input_sha256, "dataset": dataset,
                   "lora_closeup_augmentation": closeup_augmentation})
        if mode == "lora":
            from training.distill_fashn_lora import train

            train(archive, weights, publisher.publish, updates=updates, closeup_augmentation=closeup_augmentation)
        else:
            from training.train_student_v31 import train

            train(archive, publisher, epochs=epochs, batch_size=2 * torch.cuda.device_count(),
                  workers=2, until_epoch=until_epoch)
        write_json(logs / "m1_worker_result.json", {"status": "complete", "mode": mode,
                   "updates": updates if mode == "lora" else None,
                   "epochs_completed": (until_epoch or epochs) if mode == "student" else None})
    except BaseException as error:
        write_json(logs / "m1_worker_result.json", {"status": "interrupted", "mode": mode,
                   "error": type(error).__name__})
        publisher.publish("Archive interrupted Milestone 1 run")
        raise
    publisher.publish("Archive completed Milestone 1 worker run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lora", "student"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--until-epoch", type=int)
    parser.add_argument("--resume-snapshot", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--closeup-augmentation", action="store_true")
    run(**vars(parser.parse_args()))
