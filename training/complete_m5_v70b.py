"""Validate V7.0-B labels, continue the fast adapter, and publish local receipts."""

import argparse
from collections import Counter
from datetime import datetime, time as local_time
import json
import os
from pathlib import Path
from shutil import copy2, disk_usage
import subprocess
import sys
from zoneinfo import ZoneInfo

from training.archive import read_lines, sha256, write_json
from training.curate_m5_v70b import RECLAIM
from training.resume_v60_inputs import write_jsonl
from training.run_m5_v70b import ADAPTER, ARCHIVE, ENV, HD_REFERENCE, LOGS


LABELS = ARCHIVE / "labels"
CHECKPOINTS = LOGS / "checkpoints"
BASELINE = Path("artifacts_archive/v60/evaluations/dual-adapters/posed-dev/0400/metrics.json")
FAST_SHA = "f136a2933590b2c070cea50e6b3f4fd0567665d6a8a3b60a0067319eb6866a29"
MIN_PAIRS = 70
TARGET = 100
TARGET_UPDATE = 1000
INTERVAL = 50
PUBLISH_PATHS = [
    ".gitignore", ".gitattributes", "README.md", "ALGORITHM_SPEC_V7_0_EXPERIENCE.md",
    "engine/evaluate_experience_v70.py", "engine/livemirror_engine.py", "engine/test_experience_v70.py",
    "engine/run_local_tryon.sh", "training/archive_m5_tops_v60.py", "training/bench_smd_v60.py",
    "training/complete_m5_v70b.py", "training/curate_m5_v70b.py", "training/eval_m5_tops_v60.py",
    "training/experience_v70.py", "training/label_m5_v60.py", "training/run_m5_v70b.py",
    "training/train_m5_v60.py", str(ARCHIVE),
]


def load(path):
    return json.loads(path.read_text())


def step(module, log_name, *args):
    status = {"phase": log_name, "updated_at": datetime.now().astimezone().isoformat()}
    write_json(ARCHIVE / "training-progress.json", status)
    with (LOGS / f"{log_name}.log").open("ab", buffering=0) as log:
        subprocess.run([sys.executable, "-u", "-m", module, *map(str,args)], check=True,
                       stdout=log, stderr=subprocess.STDOUT, env=ENV)


def verify_trajectory(folder, receipt):
    import numpy as np

    for name, height, width in (("trajectory.npz", 864, 576), ("fast-condition.npz", 576, 384)):
        path = folder / name
        if not path.is_file() or sha256(path) != receipt["files"].get(name):
            return False
        with np.load(path, allow_pickle=False) as item:
            if (item["scene"].shape, item["pose"].shape, item["garment"].shape, item["garment_pose"].shape) != (
                (height, width, 3), (height, width, 1), (height, width, 3), (height, width, 1)):
                return False
            l, t, r, b = item["padding_ltrb"]
            if min(l, t, r, b) < 0 or l + r >= width or t + b >= height:
                return False
            if name == "trajectory.npz":
                states, times, masks = item["student_states"], item["student_times"], item["masks"]
                if (states.shape != (4, height, width, 3) or not np.isfinite(states).all()
                        or times.shape != (4,) or times[0] != 0 or times[-1] != 1 or not np.all(np.diff(times) > 0)
                        or masks.shape != (height, width, 3) or not masks[..., 0].any()):
                    return False
    return True


def collect_labels():
    prior_manifest = RECLAIM / "accepted.jsonl"
    approved = load(RECLAIM / "acceptance.json")
    prior = read_lines(prior_manifest)
    if len(prior) != 36 or sha256(prior_manifest) != approved["accepted_manifest_sha256"]:
        raise ValueError("The pinned 36-pair reclaimed manifest has changed")
    inherited = [{**row, "source_archive": str(RECLAIM)} for row in prior]
    reused_ids = {row["garment_id"] for row in prior}
    new, rejected = [], []
    candidates = read_lines(LABELS / "candidates.jsonl")
    if len(candidates) != len({row["job_id"] for row in candidates}):
        raise ValueError("The new manifest repeats a person source group")
    for row in candidates:
        if row["split"] != "train" or row["source_kind"] != "licensed_photo" or row["garment_id"] in reused_ids:
            raise ValueError(f"Unexpected portrait or garment in the training split: {row['name']}")
        folder = LABELS / row["name"]
        report = folder / "teacher.json"
        if not report.is_file():
            continue
        try:
            receipt = load(report)
            if receipt["sample_id"] != row["sample_id"]:
                raise ValueError("Sample provenance mismatch")
            qc = receipt["qc"]
            reasons = set(qc["rejections"])
            if not reasons and (qc.get("face_alpha") != 0. or qc.get("top_black_wedge_pixels") != 0
                                 or qc.get("black_padding_spill_pixels") != 0):
                reasons.add("strict_face_or_padding_gate")
            if not reasons and qc.get("old_clothes_review_flag"):
                reasons.add("structured_old_clothing_residue")
            if not reasons and not verify_trajectory(folder, receipt):
                reasons.add("invalid_trajectory")
            if reasons:
                rejected.append({"name": row["name"], "reasons": sorted(reasons)})
                continue
            new.append({**row, "source_archive": str(LABELS), "artifacts": receipt["files"],
                        "teacher_sha256": sha256(report), "qc_approval": "automatic_v70b"})
        except (ValueError, OSError, KeyError) as error:
            rejected.append({"name":row["name"], "reasons":["receipt_error"], "error":str(error)})
    accepted = inherited + new
    write_jsonl(ARCHIVE / "accepted.jsonl", accepted)
    write_jsonl(ARCHIVE / "rejected.jsonl", rejected)
    summary = {"accepted": len(accepted), "reclaimed": len(inherited), "new_accepted": len(new),
               "new_attempted": len(new) + len(rejected), "new_candidates": len(candidates),
               "new_rejected": len(rejected), "ready_for_training": len(accepted) >= MIN_PAIRS,
               "target_reached": len(accepted) >= TARGET, "min_train_pairs": MIN_PAIRS,
               "by_category": dict(Counter(row["garment_category"] for row in accepted)),
               "rejection_reasons": dict(Counter(reason for row in rejected for reason in row["reasons"])),
               "accepted_manifest_sha256": sha256(ARCHIVE / "accepted.jsonl")}
    write_json(ARCHIVE / "acceptance.json", summary)
    print(summary, flush=True)
    return summary


def checkpoint_verified(folder):
    info = load(folder / "checkpoint.json")
    for name, expected in info["files"].items():
        if sha256(folder / name) != expected:
            raise ValueError(f"Checkpoint asset changed: {folder}/{name}")
    return info


def save_checkpoint(absolute):
    source = CHECKPOINTS / f"update-{absolute:04d}"
    checkpoint_verified(source)
    end = ARCHIVE / "checkpoints" / source.name
    end.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if not path.is_file():
            continue
        target = end / path.name
        if not target.exists():
            try:
                os.link(path, target)
            except OSError:
                copy2(path, target)
    checkpoint_verified(end)
    return end


def compare():
    base = load(BASELINE)
    if (base["adapter_sha256"] != FAST_SHA or base["canvas_hw"] != [576, 384]
            or base["steps"] != 3 or base["rope_scale"] != 1.5 or base["aggregate_median"]["count"] != 18):
        raise ValueError("Pinned Update-400 comparison is invalid")
    baseline_cases = {row["name"]: row for row in base["cases"]}
    entries = []
    for path in sorted((ARCHIVE / "dev").glob("update-*/metrics.json")):
        result = load(path)
        if not result.get("complete") or len(result["cases"]) != 18:
            continue
        paired = {row["name"]: row for row in result["cases"]}
        same_condition = paired.keys() == baseline_cases.keys() and all(
            row["conditioning_sha256"] == baseline_cases[name]["conditioning_sha256"]
            for name,row in paired.items())
        current = result["aggregate_median"]
        eligible = (same_condition and current["lpips"] < .32615 and current["face_alpha_nonzero"] == 0
                    and current["black_wedge_nonzero"] == 0
                    and all(not (set(row["structure_failures"]) - set(baseline_cases[name]["structure_failures"]))
                            for name, row in paired.items()))
        entries.append({"update": int(path.parent.name.split("-")[-1]), "metrics": current,
                        "same_pinned_conditioning": same_condition, "passes_numeric_gate": eligible,
                        "report": str(path), "adapter_sha256": result["adapter_sha256"]})
    write_json(ARCHIVE / "dev-comparison.json", {"baseline": base["aggregate_median"],
                                                "baseline_sha256": FAST_SHA, "checkpoints": entries})
    return entries


def visual_comparison(best):
    from PIL import Image, ImageDraw

    base_dir = BASELINE.parent
    other_dir = Path(best["report"]).parent
    output = ARCHIVE / "evaluations" / "dev18-comparison"
    output.mkdir(parents=True, exist_ok=True)
    for start in range(1, 19, 6):
        width, height = 260, 205
        sheet = Image.new("RGB", (4*width, 6*(height+24)+28), "#eceeeb")
        text = ImageDraw.Draw(sheet)
        for column, heading in enumerate(("Garment", "Teacher", "Update-400", f'Update-{best["update"]}')):
            text.text((column*width+7,8), heading, fill="#202020")
        for row, i in enumerate(range(start, start+6)):
            name = f"dev-{i:02d}"
            paths = (other_dir/name/"garment.png", other_dir/name/"teacher.png", base_dir/name/"student.png",
                     other_dir/name/"student.png")
            y = 28+row*(height+24)
            text.text((8,y+3), name, fill="#202020")
            for column, path in enumerate(paths):
                with Image.open(path) as image:
                    pane = image.convert("RGB")
                    pane.thumbnail((width, height), Image.Resampling.LANCZOS)
                    sheet.paste(pane,(column*width+(width-pane.width)//2,y+19+(height-pane.height)//2))
        sheet.save(output / f"dev-{start:02d}-{start+5:02d}.jpg", quality=94)


def curves():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    records = []
    for folder in sorted(CHECKPOINTS.glob("update-*")):
        if not (folder/"checkpoint.json").is_file():
            continue
        update = int(folder.name.split("-")[-1])
        for log in sorted(folder.glob("metrics-*.jsonl"), reverse=True):
            rows = read_lines(log)
            if [row["update"] for row in rows] == list(range(update-INTERVAL+1,update+1)):
                records += rows
                break
    if not records:
        return
    write_jsonl(ARCHIVE / "metrics-history.jsonl", records)
    comparison = load(ARCHIVE/"dev-comparison.json")
    x = [400, *[item["update"] for item in comparison["checkpoints"]]]
    y = [comparison["baseline"]["lpips"], *[item["metrics"]["lpips"] for item in comparison["checkpoints"]]]
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    axes[0].plot([row["update"] for row in records],[row["loss"] for row in records],linewidth=.8,color="#286d91")
    axes[0].set(xlabel="Update",ylabel="Training objective")
    axes[1].plot(x,y,"o-",color="#9b5738")
    axes[1].set(xlabel="Update",ylabel="Median Teacher-aligned LPIPS on dev-18")
    for axis in axes:
        axis.grid(alpha=.2)
    figure.savefig(ARCHIVE / "loss-curves.png", dpi=155)
    plt.close(figure)


def train():
    window = load(ARCHIVE / "run-window.json")
    label_deadline = datetime.fromisoformat(window["label_deadline"])
    approval = collect_labels()
    if approval["accepted"] < MIN_PAIRS and approval["new_attempted"] < approval["new_candidates"]:
        extension = label_deadline.replace(hour=5, minute=40)
        if datetime.now(ZoneInfo("Asia/Shanghai")) < extension:
            try:
                step("training.label_m5_v60", "native_teacher_extension", "--output", LABELS,
                     "--mode", "label", "--maskless", "--cache-limit-mib", 512, "--deadline", extension.timestamp())
            except subprocess.CalledProcessError as error:
                write_json(ARCHIVE / "teacher-extension-interruption.json", {"exit_code": error.returncode})
            approval = collect_labels()
    if approval["accepted"] < MIN_PAIRS:
        write_json(ARCHIVE / "training-result.json", {"training_started": False, "accepted": approval["accepted"],
                                                      "reason": "verified_pair_floor_missed"})
        return
    deadline = label_deadline.replace(hour=8, minute=10)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    errors = []
    completed = 400
    for until in range(INTERVAL, TARGET_UPDATE - 400 + 1, INTERVAL):
        absolute = 400 + until
        folder = CHECKPOINTS / f"update-{absolute:04d}"
        if datetime.now(ZoneInfo("Asia/Shanghai")) >= deadline or disk_usage(ARCHIVE).free < 3*1024**3:
            errors.append({"stage":"train","update":absolute,"error":"morning or disk reserve boundary"})
            break
        if not (folder / "checkpoint.json").is_file():
            for attempt in range(2):
                try:
                    step("training.train_m5_v60", f"train-{absolute:04d}-{attempt+1}", "--labels", ARCHIVE,
                         "--output", CHECKPOINTS, "--until", until, "--total", TARGET_UPDATE-400,
                         "--interval", INTERVAL, "--offset", 400, "--fast-only", "--rope-scale", 1.5,
                         "--min-pairs", MIN_PAIRS, "--ema-decay", .995, "--clear-every", 1,
                         "--cache-limit-mib", 512, "--initial", ADAPTER)
                    break
                except subprocess.CalledProcessError as error:
                    errors.append({"stage":"train","update":absolute,"exit_code":error.returncode,"attempt":attempt+1})
            if not (folder / "checkpoint.json").is_file():
                break
        checkpoint_verified(folder)
        completed = absolute
        if absolute % 200 == 0:
            checkpoint = save_checkpoint(absolute)
            output = ARCHIVE / "dev" / checkpoint.name
            try:
                step("training.eval_m5_tops_v60", f"dev-{absolute:04d}", "--canvas", "serving",
                     "--adapter", checkpoint/"ema.safetensors", "--rope-scale", 1.5, "--preserve-hem",
                     "--cache-limit-mib", 512, "--output", output)
            except subprocess.CalledProcessError as error:
                errors.append({"stage":"evaluation","update":absolute,"exit_code":error.returncode})
        compare()
        curves()
    entries = compare()
    if completed > 400:
        save_checkpoint(completed)
    result = {"training_started": True, "last_update": completed, "continuation_updates": completed - 400,
              "target_update": TARGET_UPDATE, "accepted": approval["accepted"], "errors": errors}
    if entries:
        best = min(entries,key=lambda row: row["metrics"]["lpips"])
        result["best_update"] = best["update"]
        visual_comparison(best)
        try:
            step("engine.evaluate_experience_v70", "camera_final", "--output", ARCHIVE/"evaluations"/"trained",
                 "--camera-only", "--cache-limit-mib", 512, "--adapter",
                 ARCHIVE/"checkpoints"/f'update-{best["update"]:04d}'/"ema.safetensors",
                 "--hd-reference", HD_REFERENCE, "--revision", f'V7.0-B Update-{best["update"]}',
                 "--prior-revision", "V7.0-A.3")
        except subprocess.CalledProcessError as error:
            errors.append({"stage":"camera_final","exit_code":error.returncode})
    write_json(ARCHIVE / "training-result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("train","publish"))
    args = parser.parse_args()
    if args.mode == "train":
        train()
    else:
        from training.publish_m5_v70b import publish

        publish()
