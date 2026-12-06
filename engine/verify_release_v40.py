"""Evaluate documented V4 release gates from archived evidence."""
import argparse
import json
from pathlib import Path

from engine.evaluate_student import POSES
from training.archive import read_lines, sha256, write_json
from training.fashn_v15 import NOISE_VERSION
from training.teacher_clothing_qc import excluded_pairs

CLOSEUPS = ("normal_indoor_shirt", "wide_outerwear")


def json_file(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def scores(value, min_psnr, min_ssim, max_lpips):
    return (value.get("psnr", -1.) >= min_psnr and value.get("ssim", -1.) >= min_ssim
            and value.get("lpips", 1.) <= max_lpips)


def verify(root):
    v30, v40 = root / "v30", root / "v40"
    logs, ev = v30 / "training_logs", v40 / "evaluations"
    excluded = excluded_pairs(v30)
    train = [row for row in read_lines(v30 / "datasets/dataset_manifest_v31_real.jsonl")
             if row.get("accepted") and row["split"] == "train" and row.get("source_kind") == "licensed_photo"
             and row["sample_id"] not in excluded
             and row.get("diffusion_steps") == 20 and row.get("noise_version") == NOISE_VERSION]
    real = len({row["original_sha256"] for row in train})
    lora = v30 / "checkpoints/fashn_v15_fast_lora.safetensors"
    student = v30 / "checkpoints/student_v31_fused_fp16.safetensors"
    acceptance = json_file(ev / "acceptance_measurements.json")
    timing = acceptance.get("timing", {}).get("576x320", {})
    loom = json_file(logs / "fashn_fast_lora_validation.json")
    lora_updates = {row["step"] for row in read_lines(logs / "fashn_fast_lora_metrics.jsonl")
                    if row.get("event") == "step" and row.get("optimizer_updated") is True}
    fine_tune = json_file(logs / "v31_best_validation.json").get("metrics", {})
    student_epochs = [item["epoch"] for item in read_lines(logs / "v31_metrics_history.jsonl")
                      if item.get("event") == "epoch"]
    visuals = json_file(ev / "visual_review.json")
    model_meta = json_file(logs / "model_provenance.json")
    correspondence = model_meta.get("correspondence", {})
    correspondence_ok = (correspondence.get("checkpoint_terms_verified") is True or (
        correspondence.get("checkpoint_loaded") is False
        and correspondence.get("initialization") == "identity_residual"
        and correspondence.get("weight_source") == "project_training_only"))
    holdout_results = acceptance.get("static", {})
    closeup_results = acceptance.get("closeups", {})
    motion = acceptance.get("motion", {})

    def chrome(path, mode):
        item = json_file(path)
        window_fps = item.get("update_cadence", {}).get("min_window_fps")
        if not (item.get("checkpoint_state") == "trained" and item.get("renderer") == mode
                and item.get("resolution") == [1280, 720]
                and item.get("student_sha256") is not None
                and item.get("student_sha256") == acceptance.get("student_sha256")
                and item.get("pretrained_feature_scales") == acceptance.get("pretrained_feature_scales")
                and item.get("browser_display_fps", 0.) >= 28 and item.get("browser_e2e_fps", 0.) >= 24
                and window_fps is not None and window_fps >= 24):
            return False
        if mode == "fashn_livemirror":
            flow_window_fps = item.get("fashn_optical_flow_cadence", {}).get("min_window_fps")
            return (item.get("fashn_optical_flow_fps", 0.) >= 24 and item.get("fashn_keyframes_during_sample", 0) > 0
                    and flow_window_fps is not None and flow_window_fps >= 24
                    and item.get("lora_sha256") is not None
                    and item.get("lora_sha256") == acceptance.get("lora_sha256"))
        return True

    def visual_pass(modes, items):
        return all(visuals.get(mode, {}).get(item, {}).get("approved") is True for mode in modes for item in items)

    def face_zero(frame):
        return (frame.get("face_core_pixels", 0) > 0 and frame.get("v31_face_core_max_alpha") == 0
                and frame.get("fashn_face_core_max_alpha") == 0)

    gates = {
        "distinct_qc_approved_real_training_pairs": real >= 950,
        "required_training_steps_and_epochs": (loom.get("step", 0) >= 1500 and len(lora_updates) >= 1500
                                               and len(student_epochs) >= 45
                                               and student_epochs == list(range(1, len(student_epochs) + 1))),
        "trained_checkpoints_match_acceptance": (lora.is_file() and student.is_file()
                                                 and acceptance.get("student_sha256") == sha256(student)
                                                 and acceptance.get("lora_sha256") == sha256(lora)),
        "pretrained_backbone_provenance": (model_meta.get("pretrained_synthesis", model_meta.get("pretrained_backbones")) is True
                                           and model_meta.get("synthesis", {}).get("checkpoint_terms_verified") is True
                                           and correspondence_ok),
        "fast_lora_teacher_similarity": scores(loom.get("candidate", {}), 28.5, .92, .055),
        "student_teacher_similarity_portrait_and_closeup":
            all(scores(fine_tune.get(shape, {}), 26.8, .905, .085) for shape in ("portrait", "closeup")),
        "six_blind_visual_approval": visual_pass(("fashn", "v31"), POSES),
        "six_blind_zero_face_alpha": all(face_zero(holdout_results.get(item, {})) for item in POSES),
        "real_normal_and_wide_720p_visual_approval": visual_pass(("fashn", "v31"), CLOSEUPS),
        "real_normal_and_wide_full_frame_zero_face_alpha": all(
            closeup_results.get(name, {}).get("native_input") == [1280, 720]
            and closeup_results[name].get("model_shape") == [576, 320]
            and face_zero(closeup_results[name]) for name in CLOSEUPS),
        "continuous_real_motion_90_frames": (motion.get("frames") == 90 and motion.get("frames_with_face", 0) > 0
                                              and motion.get("face_alpha_max") == 0
                                              and visual_pass(("fashn", "v31"), ("raise_forearms_90_frames",))),
        "m5_fp16_model_latency": timing.get("model_p50", 1e6) <= 26 and timing.get("model_p95", 1e6) <= 34,
        "chrome_v31_720p": chrome(ev / "chrome_v31_720p.json", "neural"),
        "chrome_fashn_720p": chrome(ev / "chrome_fashn_720p.json", "fashn_livemirror"),
    }
    return {"release_ready": all(gates.values()), "accepted_real_pairs": real,
            "gates": gates, "outstanding": [gate for gate, passed in gates.items() if not passed]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts_archive"))
    args = p.parse_args()
    result = verify(args.archive)
    destination = args.archive / "v40/evaluations/acceptance_status.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["release_ready"] else 1)
