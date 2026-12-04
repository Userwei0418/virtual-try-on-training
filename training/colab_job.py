"""Run the archived teacher factory and student trainer from an H100/A100 Colab."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from time import perf_counter
from zipfile import ZipFile

import torch

from training.archive import SEED, inventory, read_lines, write_json

TEACHER_REPO = "https://github.com/fashn-AI/fashn-vton-1.5.git"
REVISION = "7c0f10af3f91ad4048fe9729c470a13ef905d25a"


def run(command, log=None, check=True, **kwargs):
    if log is None:
        return subprocess.run(command, check=check, **kwargs)
    print("Running", " ".join(map(str, command)), flush=True)
    with log.open("a", encoding="utf-8") as stream:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1, **kwargs)
        for line in child.stdout:
            stream.write(line)
            stream.flush()
            print(line, end="", flush=True)
        code = child.wait()
    if check and code:
        raise subprocess.CalledProcessError(code, command)
    return code


def repository_revision(repository):
    return subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()


def unpack(archive_path, destination):
    destination.mkdir(exist_ok=True, parents=True)
    with ZipFile(archive_path) as packaged:
        for member in packaged.infolist():
            if member.is_dir():
                continue
            path = (destination / member.filename).resolve()
            if not path.is_relative_to(destination.resolve()):
                raise ValueError(f"Unexpected archive member {member.filename}")
            if not path.exists():
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(packaged.read(member))


def build_pairs_pack(archive):
    import zstandard
    datasets = archive / "datasets"
    bundle = datasets / "teacher_pairs.tar.zst"
    partial = bundle.with_suffix(".zst.tmp")
    with partial.open("wb") as destination:
        with zstandard.ZstdCompressor(level=5,threads=4).stream_writer(destination,closefd=False) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as packaged:
                for pair in sorted((datasets/"teacher_pairs").iterdir()):
                    packaged.add(pair, arcname=pair.name)
    os.replace(partial,bundle)


def work(root):
    start = perf_counter()
    if not root.is_dir() or root.parent != Path("/content/drive/MyDrive"):
        raise RuntimeError("The specified Google Drive root must be mounted")
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    if not any(name in gpu for name in ("H100","A100")) or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected H100 or A100 BF16, got {gpu}")

    archive = root / "artifacts_archive"
    logs = archive / "training_logs"
    source_folder = archive / "datasets/sources"
    weights = source_folder / "fashn_weights"
    for path in (logs,source_folder,weights):
        path.mkdir(exist_ok=True,parents=True)

    log = logs / "colab_console.log"
    snapshot = logs / "environment.json"
    if snapshot.is_file():
        environment = json.loads(snapshot.read_text())
    else:
        environment = {}
    compute = environment.get("compute_units",{"before":None,"after":None})
    info = {"gpu":gpu,"vram_gib":torch.cuda.get_device_properties(0).total_memory / 2**30,
            "torch":str(torch.__version__),"cuda":torch.version.cuda,"teacher_revision":REVISION,
            "compute_units":compute,"seed":SEED,"drive_root":str(root),
            "driver":subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                             text=True).strip()}
    environment.update({"colab_run":info})
    write_json(snapshot,environment)
    if any(v is None for v in compute.values()):
        print("Compute credits are recorded from the Colab account UI, not estimated from runtime.",flush=True)

    unpack(root/"pfwarp-launch.zip",root/"sources")
    src = root / "cc0-source-frames.zip"
    if not src.is_file():
        raise FileNotFoundError("Upload and verify cc0-source-frames.zip in the Drive root")
    source = source_folder / "cc0_frames"
    if not (source/"source_pool.jsonl").is_file():
        unpack(src,source)
    teacher = Path("/content/fashn-vton")
    if not teacher.is_dir():
        run(["git","clone","--quiet",TEACHER_REPO,str(teacher)],log)
    if repository_revision(teacher) != REVISION:
        run(["git","-C",str(teacher),"checkout","--quiet",REVISION],log)
    os.environ["HF_HOME"] = str(source_folder/"huggingface")
    os.environ["TORCH_HOME"] = str(source_folder/"torch_models")
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    run([sys.executable, "-m", "pip", "install", "-q", str(teacher), "mediapipe", "lpips",
         "scikit-image", "matplotlib", "zstandard", "safetensors"],log)
    manager = teacher / "scripts/download_weights.py"
    download = f"""import runpy
ns = runpy.run_path({str(manager)!r})
ns['download_tryon_model']({str(weights)!r})
ns['download_dwpose_models']({str(weights)!r})
"""
    run([sys.executable,"-c",download],log)
    stage1 = [sys.executable,"-u","-m","training.teacher_factory","--archive",str(archive),
              "--source",str(source),"--weights",str(weights)]
    rc = run([*stage1,"--compile"],log,check=False)
    if rc:
        append = logs/"compile_fallback.json"
        write_json(append, {"compile_attempt_exit_code":rc,"retry":"eager from last persisted sample"})
        run(stage1,log)
    build_pairs_pack(archive)
    write_json(archive/"MANIFEST.json",inventory(archive))
    run([sys.executable,"-u","-m","training.train_student","--archive",str(archive)],log)
    environment["colab_run"]["elapsed_seconds"] = perf_counter() - start
    write_json(snapshot,environment)
    write_json(archive/"MANIFEST.json",inventory(archive))
    print("Colab labels, weights, logs and checksums saved to", archive, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive",type=Path,required=True)
    work(parser.parse_args().drive)
