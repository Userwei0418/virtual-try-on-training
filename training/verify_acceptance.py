"""Report the requested acceptance gates from verified trained-run artifacts."""
import argparse
import json
from pathlib import Path

from training.archive import verify

POSES = {"front", "side", "arm", "contrast", "turn40", "crossed"}
CHECKPOINTS = (
    "phaseA_flow_warmup_last.pt", "phaseB_epoch_020.pt", "phaseB_epoch_040.pt", "phaseB_epoch_060.pt",
    "pf_warptryon_best_ema.pt", "pf_warptryon_m5_fp16.safetensors",
)


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def sufficient(row, tests):
    return all(key in row and isinstance(row[key], (int,float)) and rule(row[key]) for key,rule in tests.items())


def acceptance(archive):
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
    parser.add_argument("--archive",type=Path,default=Path("artifacts_archive"))
    args=parser.parse_args()
    gates=acceptance(args.archive)
    print(json.dumps(gates,indent=2))
    raise SystemExit(0 if all(gates.values()) else 1)
