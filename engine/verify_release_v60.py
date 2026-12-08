"""Check V6 release measurements before changing the production listeners."""

import argparse
import json
import math
from pathlib import Path

from training.archive import sha256, write_json


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def verify(root, adapter):
    results = root / "evaluations"
    digest = sha256(adapter)
    failures, receipts = [], {}

    def load(name):
        file = results / name
        if not file.is_file():
            failures.append(f"missing:{name}")
            return {}
        record = json.loads(file.read_text())
        receipts[name] = {"path": str(file), "sha256": sha256(file)}
        if record.get("adapter_sha256") != digest:
            failures.append(f"checkpoint_mismatch:{name}")
        return record

    matrix = load("holdout-matrix-summary.json")
    if matrix and not matrix.get("matrix_passed"):
        failures.extend(matrix.get("gate_failures") or ["holdout_matrix"])
    evidence = load("release-visual-v60.json")
    for category, target in (("legacy", 6), ("blind_pose", 6), ("closeup_720p", 2), ("flow", 96)):
        reviewed = evidence.get("categories", {}).get(category, [])
        if len(reviewed) < target or len({row.get("id") for row in reviewed}) < target:
            failures.append(f"insufficient:{category}")
        for row in reviewed:
            retained = row.get("retained_original_clothes_ratio")
            if (not row.get("visually_passed") or not finite(retained) or retained >= .05
                    or row.get("face_alpha") != 0):
                failures.append(f"visual:{category}:{row.get('id', 'unknown')}")
    if (not evidence.get("unseen_contact_sheet_passed") or not evidence.get("local_private_replay_passed")
            or evidence.get("private_replay_remote_requests") != 0):
        failures.append("missing_visual_contact_sheet_or_local_motion_gate")
    live = load("chrome-release-v60.json")
    if not finite(live.get("min_window_fps")) or live["min_window_fps"] < 24:
        failures.append("chrome_min_5s_fps")
    if not finite(live.get("display_fps")) or live["display_fps"] < 28.5:
        failures.append("chrome_display_fps")
    if live.get("source_width") != 1280 or live.get("source_height") != 720:
        failures.append("chrome_720p_capture")
    if live.get("serving_gpu_class") != "L4" or not finite(live.get("keyframe_l4_p50_ms")) or live["keyframe_l4_p50_ms"] > 2500:
        failures.append("l4_serving_latency")
    switches = live.get("switches", [])
    if len(switches) < 5 or len({row.get("garment_id") for row in switches}) < 5 or any(
            row.get("keyframes_before_correct") != 1 or row.get("stale_frames") != 0 for row in switches):
        failures.append("live_garment_switch")
    report = {"release": "v60", "adapter_sha256": digest, "passed": not failures, "failed_gates": failures,
              "receipts": receipts}
    write_json(results / "v60-release-gates.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive/v60"))
    p.add_argument("--adapter", type=Path, required=True)
    args = p.parse_args()
    report = verify(args.archive, args.adapter)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
