"""Check the measured V4.1 standalone LiveMirror release gates."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open

from training.archive import sha256, write_json

POSES = ("front", "side", "arm", "contrast", "turn40", "crossed")
CLOSEUPS = ("normal_indoor_shirt", "wide_outerwear")


def document(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def verify(root):
    v40 = root / "v40"
    evidence = v40 / "evaluations/v41"
    weight = v40 / "checkpoints/fashn_v15_fast_lora.safetensors"
    digest = sha256(weight) if weight.is_file() else None
    metadata = {}
    if digest:
        with safe_open(weight, framework="pt") as adapter:
            metadata = adapter.metadata() or {}

    holdout = document(evidence / "heldout_four_step.json")
    score = holdout.get("means", {})
    photo = document(evidence / "visual_measurements.json")
    frames = photo.get("cases", {})
    review = document(evidence / "visual_review.json")
    browser = document(evidence / "chrome_720p.json")
    browser_flow = browser.get("fashn_optical_flow_cadence", {})
    updates = browser.get("update_cadence", {})

    def face_safe(name):
        current = frames.get(name, {})
        return current.get("face_core_pixels", 0) > 0 and current.get("face_core_max_alpha") == 0

    gates = {
        "step1250_weights_match_evidence": (digest is not None and metadata.get("training_weight_step") == "1250"
            and digest == holdout.get("adapter_sha256") == photo.get("adapter_sha256") == browser.get("lora_sha256")),
        "heldout_quality": (len(set(holdout.get("teacher_pairs", ()))) == 55 and holdout.get("steps") == 4
            and score.get("psnr", 0) >= 28.5 and score.get("ssim", 0) >= .92 and score.get("lpips", 1) <= .060),
        "six_poses_zero_face_alpha": all(face_safe(name) for name in POSES),
        "two_720p_closeups_zero_face_alpha_full_frame": all(face_safe(name)
            and frames[name].get("native_input") == [1280, 720] and frames[name].get("full_frame_composite") is True
            for name in CLOSEUPS),
        "visual_review_wide_outerwear_print": (review.get("wide_outerwear_print_improved") is True
            and review.get("rectangular_crop_box") is False),
        "chrome_720p_live_flow": (browser.get("model_version") == "v41"
            and browser.get("renderer") == "fashn_livemirror" and browser.get("resolution") == [1280, 720]
            and browser.get("browser_display_fps", 0) >= 28 and browser.get("fashn_optical_flow_fps", 0) >= 24
            and (browser_flow.get("min_window_fps") or 0) >= 24 and (updates.get("min_window_fps") or 0) >= 24
            and browser.get("fashn_keyframes_during_sample", 0) > 0),
        "colab_keyframe_worker_used": browser.get("keyframe_backend") == "colab",
    }
    return {"release_ready": all(gates.values()), "gates": gates,
            "outstanding": [name for name, passed in gates.items() if not passed]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts_archive"))
    root = parser.parse_args().archive
    result = verify(root)
    output = root / "v40/evaluations/v41/acceptance_status.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["release_ready"] else 1)
