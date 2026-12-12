"""Train, evaluate and archive V7.1 branches A then B on the dedicated Mac Studio."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

from engine.evaluate_experience_v70 import sheet
from training.archive import read_lines, sha256, write_json
from training.eval_studio_v71 import DEV_IDS, FIXTURES, HARD_CASES, hydrate, jobs, verify_fixtures
from training.evaluate_u1pro_v71 import read_json
from training.teacher_factory import REVISION
from training.train_studio_v71 import (BRANCHES, EFFECTIVE_BATCH, FAST_INITIAL, INITIAL_HASHES, INTERVAL,
                                        SOURCE, hardware_guard, verify_lock)
from training.v71_training_data import DATA_COMMIT, OUTPUT, PACKAGE, STAGED, WEIGHTS, hydrate_release, locked_data


@contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".studio-run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A V7.1 runner already owns this output directory") from error
        yield


def run_phase(module, log, *args):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab", buffering=0) as stream:
        subprocess.run([sys.executable, "-u", "-m", f"training.{module}", *map(str, args)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def verified_checkpoint(path, branch, update, total, approval):
    receipt = read_json(path / "checkpoint.json")
    if receipt["update"] != update or receipt["metadata"].get("v71_branch") != branch:
        raise ValueError(f"Wrong checkpoint in {path}")
    metadata = receipt["metadata"]
    if (metadata.get("v71_total_updates") != str(total)
            or metadata.get("v71_manifest_sha256") != approval["training_manifest_sha256"]
            or metadata.get("v71_endpoint_sha256") != approval["endpoint_manifest_sha256"]
            or metadata.get("v71_initializer_sha256") != INITIAL_HASHES[branch]):
        raise ValueError(f"Checkpoint schedule or dataset has changed at {path}")
    required = {"adapter.safetensors", "ema.safetensors", "adamw.safetensors"}
    if set(receipt["files"]) != required or any(sha256(path / name) != checksum for name, checksum in receipt["files"].items()):
        raise ValueError(f"Broken checkpoint {path}")
    stats = path / metadata["v71_metrics"]
    if [row["update"] for row in read_lines(stats)] != list(range(update-INTERVAL+1, update+1)):
        raise ValueError(f"Incomplete training metrics for completed checkpoint {path}")
    return receipt


def evaluation_ready(folder, adapter, gate):
    metrics = folder / "metrics.json"
    if not metrics.is_file():
        return False
    report = read_json(metrics)
    if report["adapter_sha256"] != sha256(adapter):
        raise ValueError(f"An unrelated adapter was evaluated at {folder}")
    if not report["complete"] or (gate and not (folder / "gate.json").is_file()):
        return False
    for row in report["cases"]:
        if sha256(folder / row["name"] / "student.png") != row["output_sha256"]:
            raise ValueError(f"Changed evaluation image in {folder}")
    return True


def eval_dev(args, branch, adapter, out, baseline=None):
    if evaluation_ready(out, adapter, baseline is not None):
        return
    comparison = () if baseline is None else ("--baseline", baseline)
    run_phase("eval_studio_v71", out / "run.log", "compare", "--branch", branch, "--adapter", adapter,
              "--output", out, "--fixtures", args.fixtures, "--weights", args.weights, "--source", args.source, *comparison)


def eval_hard(args, branch, adapter, out):
    if not evaluation_ready(out, adapter, False):
        run_phase("eval_studio_v71", out / "run.log", "hard", "--branch", branch, "--adapter", adapter,
                  "--output", out, "--fixtures", args.fixtures, "--weights", args.weights, "--source", args.source)


def rgba_on_white(path):
    with Image.open(path) as image:
        foreground = image.convert("RGBA")
        canvas = Image.new("RGBA", image.size, "white")
        canvas.alpha_composite(foreground)
    return np.asarray(canvas.convert("RGB"))


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def review_sheets(fixtures, output, chosen_eval, comparison, hard_before, hard_after):
    rows = []
    for name, _, person, garment in jobs(fixtures):
        rows.append((name, (rgba_on_white(garment), rgb(person), rgb(comparison / name / "student.png"),
                           rgb(chosen_eval / name / "student.png"))))
    for index in range(0, len(DEV_IDS), 6):
        sheet(output / f"review-dev-{index+1:02d}-{index+6:02d}.jpg", rows[index:index+6],
              ("Flat lay", "Source", "Update-400", "V7.1 EMA"))
    rows = []
    for name, heading in HARD_CASES.items():
        folder = fixtures / "hard" / name
        rows.append((heading, (rgba_on_white(folder / "garment.png"), rgb(folder / "source.png"),
                              rgb(hard_before / name / "student.png"), rgb(hard_after / name / "student.png"))))
    sheet(output / "review-v70a3-hard-cases.jpg", rows, ("Flat lay", "Source", "Update-400", "V7.1 EMA"))


def data_point(name, aggregate, *, passed=None):
    return {"checkpoint": name, "lpips": aggregate["lpips"], "psnr_db": aggregate["psnr_db"],
            "face_alpha_nonzero": aggregate["face_alpha_nonzero"], "automatic_gate_passed": passed}


def curve_file(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def training_options(args, branch, batch):
    release = () if args.release is None else ("--release", args.release)
    return ("--branch", branch, "--total", args.total, "--cache-gib", args.cache_gib, "--output", args.output,
            "--staged", args.staged, "--weights", args.weights, "--source", args.source, "--batch-size", batch, *release)


def choose_batch(args, host, branch, approval):
    if host["unified_memory_bytes"] >= 64 * (1 << 30):
        return 2
    diagnostics = args.output / branch / "memory-preflight"
    choice = diagnostics / "selection.json"
    budget = host["unified_memory_bytes"] * 0.75
    identity = {"manifest_sha256": approval["training_manifest_sha256"], "cache_gib": args.cache_gib, **host}
    if choice.is_file():
        prior = read_json(choice)
        if prior["inputs"] == identity:
            return prior["batch_size"]
        raise ValueError("Use a separate output directory for a different memory preflight configuration")
    for batch in (2, 1):
        report = diagnostics / f"batch-{batch}.json"
        log = diagnostics / f"batch-{batch}.log"
        try:
            run_phase("train_studio_v71", log, *training_options(args, branch, batch), "--smoke-report", report)
        except subprocess.CalledProcessError as error:
            message = log.read_text(errors="replace").lower()
            memory_failure = error.returncode == -9 or any(term in message for term in (
                "out of memory", "failed to allocate", "insufficient memory", "resource exhausted"))
            if batch == 1 or not memory_failure:
                raise
            continue
        measured = read_json(report)
        peak = max(mode["peak_mlx_bytes"] for mode in measured["modes"].values())
        if peak <= budget:
            write_json(choice, {"inputs": identity, "batch_size": batch, "gradient_accumulation": EFFECTIVE_BATCH // batch,
                                "peak_mlx_bytes": peak, "peak_budget_bytes": int(budget)})
            return batch
    raise RuntimeError(f"Both {branch} batch sizes exceeded the available MLX memory budget")


def run_branch(args, branch, approval, batch):
    output = args.output / branch
    output.mkdir(parents=True, exist_ok=True)
    if branch == "fast":
        update400 = baseline = args.fixtures / "golden/fast"
    else:
        baseline = output / "dev-step1250"
        update400 = output / "dev-update400"
        eval_dev(args, branch, BRANCHES[branch][2], baseline)
        eval_dev(args, branch, FAST_INITIAL, update400)
    curve = [data_point("Update-400", read_json(update400 / "metrics.json")["aggregate_median"])]
    if branch == "native":
        curve.append(data_point("Step-1250", read_json(baseline / "metrics.json")["aggregate_median"]))
    checkpoints = []
    for update in range(INTERVAL, args.total+1, INTERVAL):
        folder = output / f"update-{update:04d}"
        if not (folder / "checkpoint.json").is_file():
            run_phase("train_studio_v71", folder / "train.log", *training_options(args, branch, batch), "--until", update)
        receipt = verified_checkpoint(folder, branch, update, args.total, approval)
        score_dir = folder / "dev18"
        eval_dev(args, branch, folder / "ema.safetensors", score_dir, baseline)
        gate = read_json(score_dir / "gate.json")
        metrics = read_json(score_dir / "metrics.json")["aggregate_median"]
        point = data_point(folder.name, metrics, passed=gate["automatic_gate_passed"])
        checkpoints.append((point, folder, receipt))
        curve.append(point)
        curve_file(output / "dev18-curve.csv", curve)
        write_json(output / "dev18-curve.json", {"branch": branch, "canvas_hw": list(BRANCHES[branch][0]),
                    "rope_scale": BRANCHES[branch][1], "rows": curve, "heldout_image_reads": 0})
        print(f"{branch} {update}: LPIPS {point['lpips']:.6f}, PSNR {point['psnr_db']:.3f} dB", flush=True)
    eligible = [item for item in checkpoints if item[0]["automatic_gate_passed"]]
    best, folder, receipt = min(eligible or checkpoints, key=lambda item: item[0]["lpips"])
    adapter = folder / "ema.safetensors"
    before, after = output / "hard-update400", output / "hard-v71"
    eval_hard(args, branch, FAST_INITIAL, before)
    eval_hard(args, branch, adapter, after)
    review_sheets(args.fixtures, output, folder / "dev18", update400, before, after)
    hard = read_json(after / "metrics.json")
    shutil.copyfile(adapter, output / "best-ema.safetensors")
    if sha256(output / "best-ema.safetensors") != receipt["files"]["ema.safetensors"]:
        raise ValueError("Final EMA bytes changed")
    report = {"branch": branch, "selected": best, "adapter_sha256": receipt["files"]["ema.safetensors"],
              "candidate_passed": bool(eligible) and all(row["face_alpha"] == 0. for row in hard["cases"]),
              "visual_signoff": "pending", "heldout_image_reads": 0}
    write_json(output / "selection.json", report)
    return report


def run(args):
    host = hardware_guard()
    trainer_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", DATA_COMMIT, trainer_revision], check=True)
    source_revision = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    if source_revision != REVISION:
        raise ValueError("Unpinned FASHN source dependency")
    with run_lock(args.output):
        if args.release is not None:
            _, approval = hydrate_release(args.release, args.staged, args.weights)
        else:
            locked_data(args.package, args.output, args.staged, args.weights)
            _, approval = verify_lock(args.output)
        if not (args.fixtures / "fixture-manifest.json").is_file():
            hydrate(args.fixtures, args.bundle)
        verify_fixtures(args.fixtures)
        scripts = ("v71_training_data.py", "archive_sense_v71.py", "train_studio_v71.py",
                   "eval_studio_v71.py", "run_studio_v71.py")
        if args.release and (args.release / "reviewed-extension.json").is_file():
            scripts += ("studio_extension_v71.py",)
        sources = {f"training/{name}": sha256(Path("training") / name) for name in scripts}
        write_json(args.output / "training-environment.json", {**host, "data_commit": DATA_COMMIT,
                    "training_code_sha256": sources,
                    "trainer_revision": trainer_revision, "fashn_source_commit": source_revision,
                    "cache_gib": args.cache_gib, "bf16": True, "effective_batch": EFFECTIVE_BATCH,
                    "memory_preflights": host["unified_memory_bytes"] < 64 * (1 << 30),
                    "total_per_branch": args.total, "heldout_image_reads": 0})
        reports = {}
        for branch in BRANCHES:
            batch = choose_batch(args, host, branch, approval)
            reports[branch] = run_branch(args, branch, approval, batch)
            write_json(args.output / "training-report.json", {"branches": reports, "complete": branch == "native",
                        "visual_signoff": "pending", "heldout_image_reads": 0})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--total", type=int, choices=(800, 1000, 1200), default=1000)
    cli.add_argument("--cache-gib", type=int, choices=range(6, 17), default=12)
    cli.add_argument("--release", type=Path)
    for name, default in {"output": OUTPUT, "package": PACKAGE, "staged": STAGED, "fixtures": FIXTURES,
                          "bundle": OUTPUT, "weights": WEIGHTS, "source": SOURCE}.items():
        cli.add_argument(f"--{name}", type=Path, default=default)
    args = cli.parse_args()
    run(args)


if __name__ == "__main__":
    main()
