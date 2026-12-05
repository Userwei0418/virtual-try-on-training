"""Report the requested acceptance gates from verified trained-run artifacts."""
import argparse
import json
from pathlib import Path

from training.archive import read_lines, verify
from training.runtime_licenses import permissive_runtime

POSES = {"front", "side", "arm", "contrast", "turn40", "crossed"}
CHECKPOINTS = (
    "phaseA_flow_warmup_last.pt", "phaseB_epoch_020.pt", "phaseB_epoch_040.pt", "phaseB_epoch_060.pt",
    "pf_warptryon_best_ema.pt", "pf_warptryon_m5_fp16.safetensors",
)


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def sufficient(row, tests):
    return all(key in row and isinstance(row[key], (int,float)) and rule(row[key]) for key,rule in tests.items())


def v20_acceptance(archive):
    validation = read(archive / "training_logs/best_validation.json")
    split = read(archive / "training_logs/training_split_v20.json")
    teacher = read(archive / "training_logs/teacher_v20_summary.json")
    timing = read(archive / "evaluations/m5_latency_profile.json")
    static = read(archive / "evaluations/static_6pose_quads/metrics.json")
    visual = read(archive / "evaluations/visual_review.json")
    license_report = read(archive / "evaluations/runtime_license_review.json")
    mirror = read(archive / "training_logs/github_verification.json")
    history = read_lines(archive / "training_logs/metrics_history.jsonl")
    epochs = {(r["phase"], r["epoch"]) for r in history if r["event"] == "epoch"}
    required = {(phase, i) for phase, count in (("A", 15), ("B", 65)) for i in range(1, count + 1)}
    checkpoints = CHECKPOINTS[:-1] + ("phaseB_epoch_065.pt", "pf_warptryon_v20_m5_fp16.safetensors")
    try:
        local = verify(archive, archive / "MANIFEST.json")
    except (OSError, ValueError):
        local = 0
    return {
        "training_checkpoints": epochs == required and all((archive / "checkpoints" / name).is_file() for name in checkpoints),
        "incremental_teacher": teacher.get("reused_v11") == 310 and teacher.get("new_flow_labeled") == 504
                             and teacher.get("strict_blind_6_diffused") == 0,
        "split_integrity": sufficient(split, {"train": lambda n: n > 0, "train_perspective_cg": lambda n: n >= 0})
                           and split["train_perspective_cg"] / split["train"] <= .15
                           and not (set(split.get("train_groups", [])) & set(split.get("val_groups", []))),
        "teacher_validation": sufficient(validation, {"psnr": lambda n: n >= 26.5, "ssim": lambda n: n >= .90,
                                                      "lpips": lambda n: n <= .09}),
        "six_blind_visual": POSES.issubset(static) and POSES.issubset(visual.get("approved_poses", []))
                            and all(sufficient(static[p], {"face_core_max_alpha": lambda n: n <= 1e-5,
                                                           "protected_head_pixels": lambda n: n > 0}) for p in POSES)
                            and all(sufficient(static[p], {"psnr": lambda n: n >= 22}) for p in ("contrast", "turn40")),
        "m5_and_chrome": sufficient(timing, {"model_p50_ms": lambda n: n <= 28, "model_p95_ms": lambda n: n <= 35,
                                             "browser_e2e_fps": lambda n: n >= 24, "browser_display_fps": lambda n: n >= 29.5}),
        "verified_dual_archive": bool(local and mirror.get("sha256_verified") and mirror.get("file_count") == local),
        "runtime_licenses": permissive_runtime(license_report.get("dependencies", {}), license_report.get("model_assets", {})),
    }


def acceptance(archive):
    if archive.name == "v20":
        return v20_acceptance(archive)

    validation = read(archive/"training_logs/best_validation.json")
    timing = read(archive/"evaluations/m5_latency_profile.json")
    temporal = read(archive/"evaluations/temporal_90f_clip/warp_error.json")
    static = read(archive/"evaluations/static_6pose_quads/metrics.json")
    visual = read(archive/"evaluations/visual_review.json")
    mirror = read(archive/"training_logs/github_verification.json")
    license_report = read(archive/"evaluations/runtime_license_review.json")
    present = [(archive/"checkpoints"/name).is_file() for name in CHECKPOINTS]
    manifest = archive/"MANIFEST.json"
    try:
        local = verify(archive,manifest)
    except (OSError,ValueError):
        local = 0
    return {
        "training_checkpoints": all(present),
        "teacher_validation": sufficient(validation,{"psnr":lambda n:n>=27.5,"ssim":lambda n:n>=.91,"lpips":lambda n:n<=.065}),
        "six_blind_visual": POSES.issubset(static) and POSES.issubset(visual.get("approved_poses",[])),
        "m5_and_chrome": sufficient(timing,{"model_p95_ms":lambda n:n<=33,"browser_e2e_fps":lambda n:n>=24}),
        "temporal": len(temporal.get("frames",[]))==90 and sufficient(temporal,{"independent_over_ema":lambda n:n>=3})
                    and visual.get("collar_popping_observed") is False,
        "verified_dual_archive": bool(local and mirror.get("sha256_verified") and mirror.get("file_count")==local),
        "runtime_licenses": license_report.get("review_passed") is True,
    }


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,default=Path("artifacts_archive/v20"))
    args=parser.parse_args()
    gates=acceptance(args.archive)
    print(json.dumps(gates,indent=2))
    raise SystemExit(0 if all(gates.values()) else 1)
