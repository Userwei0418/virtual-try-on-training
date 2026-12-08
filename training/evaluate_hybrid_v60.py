"""Render the wider Hybrid Official Teacher fixtures and the 18 sealed-dev pairs locally."""

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
import torch

from engine.fashn_mlx import MlxFashn, local_pose_detector
from engine.livemirror_engine import sized_maps
from training.archive import read_lines, sha256, write_json
from training.evaluate_agnostic_v52 import psnr
from training.evaluate_teacher_v60_reference import change_metrics, composite_for_reference, open_image, paste_raw, person_inputs
from training.fashn_v15 import BASE_SHA256, FAST, NATIVE, pack_noise, upstream
from training.garment_shape_v60 import garment_shape
from training.garments_v60 import active_catalog
from training.hybrid_teacher_v60 import HybridConditioner, body_context
from training.plan_pairs_v60 import PLAN
from training.prepare_webcam_v50 import source_crops
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import PoseReader
from training.teacher_preprocessing_v60 import flat_lay


WIDE_CASES = (4, 35, 50, 56, 52, 63)
HARD_CORROBORATION = (52, 56, 4, 7)


def fixtures(args, plan):
    if args.group == "wider":
        approved = {i: (row, person, cloth) for i, row, person, cloth in person_inputs(args.archive, args.people, args.garments)}
        return [(str(i), *approved[i]) for i in WIDE_CASES]
    if args.group == "hard":
        from copy import copy

        dev_args = copy(args)
        dev_args.group = "dev"
        dev = [item for item in fixtures(dev_args, plan) if item[0] in ("dev-04", "dev-05")]
        approved = {i: (row, person, cloth) for i, row, person, cloth in person_inputs(args.archive, args.people, args.garments)}
        return [(str(i), *approved[i]) for i in HARD_CORROBORATION[:2]] + dev + [
                (str(i), *approved[i]) for i in HARD_CORROBORATION[2:]]
    from training.resume_v60_inputs import make_plan, people_split
    from training.teacher_v60 import unseen_rows
    active = [row for row in active_catalog(args.garments) if row["split"] == "train"]
    people = people_split(Path.cwd())
    corrected, expected_dev = make_plan(plan, people, active)
    result = unseen_rows(corrected, active, development=True)
    assigned_sources = {row["sample_id"]: source for row, source in people if row["v60_role"] == "development"}
    if (len(result) != 18 or {row["garment_id"] for row in result} != expected_dev
            or any(row["person_id"] not in assigned_sources for row in result)):
        raise ValueError("Expected the same 18 development garments outside the training assignment plan")
    return [(f"dev-{i:02d}", row, assigned_sources[row["person_id"]] / row["pair"] / "person.png", args.garments / row["garment_path"])
            for i, row in enumerate(result, 1)]


def panel(root, names, title, cols):
    from training.audit_v60_calibration import tile

    panel = Image.new("RGB", (300*len(cols), 28+170*len(names)), "#181b21")
    draw = ImageDraw.Draw(panel)
    for i, (label, _) in enumerate(cols):
        draw.text((i*300+8, 7), label, fill="white")
    for i, name in enumerate(names):
        folder = root / name
        for c, (_, file) in enumerate(cols):
            path = folder / file
            if path.exists():
                panel.paste(tile(open_image(path, "RGBA" if file == "garment.png" else "RGB")), (c*300, 28+170*i))
        draw.text((8, 174+170*i), name, fill="white")
    panel.save(root / title, quality=92)


def stage(args, rows):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    parents = {row["sample_id"]: (path, pose) for row, path, pose in source_crops(args.people.parent)}
    detect = PoseReader()
    for name, row, cropped, cloth in rows:
        folder = args.output / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "inputs.json").is_file():
            continue
        if sha256(cloth) != row["garment_sha256"] or sha256(cropped) != row["input_sha256"]:
            raise ValueError(f"Input hash changed for {name}")
        path, pose = parents.get(row["person_id"], (cropped, cropped.with_name("pose33.npy")))
        if path != cropped and sha256(path) != row["parent_sha256"]:
            raise ValueError(f"Parent frame hash changed for {name}")
        original, narrow = open_image(path, "RGB"), open_image(cropped, "RGB")
        points = detect(np.asarray(original)) if pose is None else np.load(pose, allow_pickle=False)
        old_pose = np.load(cropped.with_name("pose33.npy"), allow_pickle=False)
        source_pose = body_context(points, *original.size) if points is not None else None
        original.save(folder / "wider-source.png")
        narrow.save(folder / "original-crop.png")
        open_image(cloth, "RGBA").save(folder / "garment.png")
        if points is not None:
            np.save(folder / "source-pose33.npy", points, allow_pickle=False)
        write_json(folder / "inputs.json", {"name": name, "sample_id": row["sample_id"], "parent": str(path),
                   "parent_sha256": sha256(path), "source_size_wh": original.size, "previous_size_wh": narrow.size,
                   "parent_available": path != cropped, "source_framing": source_pose,
                   "previous_framing": body_context(old_pose, *narrow.size), "garment_id": row["garment_id"],
                   "garment_category": row["garment_category"], "seed": row["seed"], "split": row["split"],
                   "known_old_outerwear": name == "52"})
        print(f"Staged {name} {original.size} {source_pose}", flush=True)
    panel(args.output, [name for name, *_ in rows], "source-framing.jpg", (("Garment", "garment.png"),
          ("Previous crop", "original-crop.png"), ("Available wider source", "wider-source.png")))


def archive_trajectory(folder, scene, pose, garment, garment_pose, noise, value, record, masks, padding):
    np.savez(folder / "training-example.npz", scene=scene, pose=pose, garment=garment, garment_pose=garment_pose,
             noise=noise, target=value, tau=np.array([item[0] for item in record]),
             trajectory_latent=np.stack([item[1] for item in record]), trajectory_velocity=np.stack([item[2] for item in record]),
             masks=masks, padding_ltrb=np.array(padding.pad_fn.padding_mem))


def model_image(runtime, value, padding, size):
    values = np.array(value, dtype=np.float32).transpose(0, 3, 1, 2)
    if not np.isfinite(values).all():
        raise FloatingPointError("Hybrid renderer returned nonfinite pixels")
    raw = runtime.utils.tensor_to_pil(torch.from_numpy(values[0]).clamp_(-1., 1.), unnormalize=True)
    return padding.unpad(raw).resize(size, Image.Resampling.BICUBIC), values[0]


def render(args, rows):
    import mlx.core as mx

    torch.set_num_threads(2)
    adapter = None if args.mode == "teacher" else args.adapter
    metric = None
    if adapter is not None:
        import lpips

        metric = lpips.LPIPS(net="alex").eval().requires_grad_(False)
    _, pose, _ = upstream(str(args.source))
    parser = SemanticParser()
    prep = HybridConditioner(parser, local_pose_detector(pose, args.weights), str(args.source))
    default = open_image(rows[0][3], "RGBA")
    runtime = MlxFashn(args.weights, default, str(args.source), lora=adapter, load_pose_detector=False, shape=NATIVE,
                       cache_limit_mib=768 if args.group == "hard" else None)
    adapter_hash = sha256(adapter) if adapter is not None else None
    summary = []
    for name, row, _, cloth_path in rows:
        folder = args.output / name
        repair = args.group == "hard"
        if args.group == "wider" and args.mode == "teacher":
            previous = args.archive / "evaluations/teacher-native-reference" / f"case-{int(name):02d}" / "R3-composite.png"
            open_image(previous, "RGB").save(folder / "r3-old-crop.png")
        if repair:
            prior = args.archive / "evaluations"
            if name.startswith("dev-"):
                old = prior / "hybrid-dev18" / name / "teacher-composite.png"
            elif name == "7":
                old = prior / "teacher-native-reference/case-07/R3-composite.png"
            else:
                old = prior / "hybrid-official-wider" / name / "teacher-composite.png"
            open_image(old, "RGB").save(folder / "baseline.png")
        inputs = json.loads((folder / "inputs.json").read_text())
        pose_path = folder / "source-pose33.npy"
        if not pose_path.is_file():
            summary.append({"name": name, "reason": "no_pose_in_parent"})
            continue
        rgb = np.asarray(open_image(folder / "wider-source.png", "RGB"))
        cloth = open_image(cloth_path, "RGBA")
        points = np.load(pose_path, allow_pickle=False)
        scene_path = folder / "scene-keepout.png"
        scene_keepout = np.asarray(open_image(scene_path, "L")) > 0 if scene_path.is_file() else None
        case = prep.prepare(rgb, points, row["garment_category"], known_outerwear=inputs["known_old_outerwear"],
                            preserve_hem=repair, repair_shape=repair,
                            sleeveless=repair and name == "dev-04",
                            erase_neckline=inputs.get("retry_neckline_erasure", False), scene_keepout=scene_keepout)
        if inputs.get("retry_tight_garment", False):
            cloth = flat_lay(cloth, tight=True)
        x0, y0, x1, y1 = case["roi"]
        crop_size = (x1-x0, y1-y0)
        scene, hint, cloth_image, cloth_hint, padding = prep.canvas(case, cloth, NATIVE)
        tokens = runtime.patch(runtime.pixels(np.concatenate((cloth_image, cloth_hint), -1)[None]), "garment_embedder")
        baseline = (args.archive / "evaluations/teacher-native-reference" / f"case-{int(name):02d}" / "R1-noise.npy"
                    if name.isdecimal() else None)
        starting = (np.load(baseline, allow_pickle=False) if baseline is not None else
                    pack_noise([row["seed"]], NATIVE, "cpu", torch.float32).numpy())
        noise = mx.array(starting.transpose(0, 2, 3, 1), dtype=mx.float16)
        input_hash = digest()
        for value in (starting, scene, hint, cloth_image, cloth_hint):
            input_hash.update(value.tobytes())
        conditioning_sha256 = input_hash.hexdigest()
        if args.mode != "teacher":
            reference = json.loads((folder / "teacher.json").read_text())
            reference_image = folder / "teacher-raw.png"
            if reference["conditioning_sha256"] != conditioning_sha256 or reference["raw_sha256"] != sha256(reference_image):
                raise ValueError(f"Teacher inputs or raw-output checksum changed for {name}")
        record = []
        if args.mode == "teacher":
            variants = (("teacher", 20, 1.5),)
        elif args.mode == "student":
            variants = (("student4", 4, 1.0), ("student3", 3, 1.0))
        else:
            variants = ((args.mode, 3, 1.0),)
        rendered = {}
        for version, steps, guidance in variants:
            receipt = folder / f"{version}.json"
            if receipt.is_file():
                rendered[version] = json.loads(receipt.read_text())
                recorded = rendered[version]
                if (recorded.get("conditioning_sha256", conditioning_sha256) != conditioning_sha256
                        or recorded.get("adapter_sha256") != adapter_hash):
                    raise ValueError(f"Condition or adapter changed for {name} {version}")
                continue
            print(f"START {version} {name}; half_body={case['framing']['half_body_supported']}", flush=True)
            started = perf_counter()
            timeline = runtime.utils.get_rf_schedule(steps, mu=1.5)

            def observe(index, time, image, velocity):
                if args.group == "wider" and index in (0, 7, 13):
                    record.append((time, np.array(image)[0].transpose(2, 0, 1), np.array(velocity)[0].transpose(2, 0, 1)))

            value = runtime.euler(noise, runtime.pixels(scene[None]), runtime.pixels(hint[None]), timeline,
                                  garment=tokens, guidance=guidance, observe=observe if version == "teacher" else None)
            seconds = perf_counter()-started
            generated, canvas = model_image(runtime, value, padding, crop_size)
            raw = paste_raw(case, generated)
            maps = sized_maps(parser(raw), (rgb.shape[1], rgb.shape[0]))
            final, _, _, qc = composite_for_reference("R4" if case["contour_erasure"] else "R1", case, raw, generated, parser, maps)
            final_maps = sized_maps(parser(final), (rgb.shape[1], rgb.shape[0]))
            Image.fromarray(case["conditioned_rgb"]).save(folder / "conditioned-roi.png")
            Image.fromarray(raw).save(folder / f"{version}-raw.png")
            Image.fromarray(final).save(folder / f"{version}-composite.png")
            comparison = {}
            if version != "teacher":
                teacher = np.asarray(open_image(reference_image, "RGB"))
                region = np.s_[y0:y1, x0:x1]
                include = np.zeros(rgb.shape[:2], dtype=bool)
                include[region] = True
                teacher_input, student_input = (torch.from_numpy(pixels[region].copy()).float().permute(2, 0, 1)[None]/127.5-1
                                                for pixels in (teacher, raw))
                comparison = {"psnr_db_raw_roi": psnr(teacher, raw, include),
                              "ssim_raw_roi": float(structural_similarity(teacher[region], raw[region], channel_axis=-1, data_range=255)),
                              "lpips_raw_roi": float(metric(teacher_input, student_input).mean())}
            if version == "teacher" and args.group == "wider":
                from training.teacher_v60 import print_mask

                fabric = maps[y0:y1, x0:x1, 4] >= .35
                erase = (case["old_maps"][y0:y1, x0:x1, 4] >= .40) & ~fabric & case["mask"] & ~case["exclusion"]
                logo = print_mask(np.asarray(generated), fabric)
                masks = padding(np.stack((fabric, logo, erase), -1).astype(np.uint8), interpolation=cv2.INTER_NEAREST_EXACT)
                archive_trajectory(folder, scene, hint, cloth_image, cloth_hint, starting[0], canvas, record, masks, padding)
                fast_scene, fast_hint, fast_cloth, fast_cloth_hint, fast_padding = prep.canvas(case, cloth, FAST)
                np.savez(folder / "fast-condition.npz", scene=fast_scene, pose=fast_hint, garment=fast_cloth,
                         garment_pose=fast_cloth_hint, padding_ltrb=np.array(fast_padding.pad_fn.padding_mem))
            rendered[version] = {"name": name, "recipe": "native_hybrid_official_v60", "steps": steps, "guidance": guidance,
                                 "seed": row["seed"], "model_seconds": seconds, "roi_ltrb": case["roi"], "framing": case["framing"],
                                 "eligible_for_training": args.group == "wider" and row["split"] == "train" and case["framing"]["half_body_supported"],
                                 "contour_erasure": case["contour_erasure"], "source_forearm_clothes": case["source_forearm_clothes"],
                                 "condition_erasure_pixels": case["condition_erasure_pixels"], "shape_repair": repair,
                                 "retry_source": inputs.get("retry_source"), "protected_scene_pixels": int(scene_keepout.sum()) if scene_keepout is not None else 0,
                                 "adapter_sha256": adapter_hash, "conditioning_sha256": conditioning_sha256,
                                 "raw_sha256": sha256(folder / f"{version}-raw.png"),
                                 "composite_sha256": sha256(folder / f"{version}-composite.png"),
                                 "qc": qc, "teacher_comparison": comparison,
                                 "shape": {"raw": garment_shape(case, maps, row["garment_category"]),
                                           "composite": garment_shape(case, final_maps, row["garment_category"])},
                                 "identity_and_body": {"raw": change_metrics(case, raw, maps),
                                                       "composite": change_metrics(case, final, final_maps)}}
            write_json(receipt, rendered[version])
            print(f"{version} {name} {seconds:.1f}s; erasure={case['contour_erasure']}", flush=True)
        summary.append({"name": name, "variants": rendered})
        write_json(args.output / f"{args.mode}-metrics.json", {"backend": "M5 MLX FP16", "cases": summary})
    names = [name for name, *_ in rows]
    if args.mode == "teacher":
        panel(args.output, names, "hybrid-overview.jpg", (("Garment", "garment.png"), ("Person", "wider-source.png"),
              ("Conditioned ROI", "conditioned-roi.png"), ("Teacher raw", "teacher-raw.png"), ("Composited", "teacher-composite.png")))
        if args.group == "wider":
            panel(args.output, names, "wider-comparison.jpg", (("Garment", "garment.png"), ("Previous crop", "original-crop.png"),
                  ("R3 composited", "r3-old-crop.png"), ("Wider parent", "wider-source.png"),
                  ("Hybrid raw", "teacher-raw.png"), ("Hybrid composited", "teacher-composite.png")))
        if args.group == "hard":
            panel(args.output, names, "hard-shape-comparison.jpg", (("Garment", "garment.png"), ("Wider source", "wider-source.png"),
                  ("Prior Teacher", "baseline.png"), ("Targeted condition", "conditioned-roi.png"),
                  ("New raw", "teacher-raw.png"), ("New composite", "teacher-composite.png")))
    elif args.mode == "student":
        panel(args.output, names, "teacher-student-overview.jpg", (("Garment", "garment.png"), ("Person", "wider-source.png"),
              ("Teacher", "teacher-composite.png"), ("4-step adapter", "student4-composite.png"), ("3-step adapter", "student3-composite.png")))
    elif all((args.output / name / f"{mode}.json").exists() for name in names for mode in ("unrolled", "smd")):
        panel(args.output, names, "smd-overview.jpg", (("Garment", "garment.png"), ("Teacher", "teacher-composite.png"),
              ("Existing 3-step", "student3-composite.png"), ("Unrolled update", "unrolled-composite.png"),
              ("SMD-style update", "smd-composite.png")))
    write_json(args.output / f"{args.mode}-metrics.json", {"backend": "M5 MLX FP16", "cases": summary})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group", choices=("wider", "dev", "hard"), required=True)
    cli.add_argument("--mode", choices=("stage", "teacher", "student", "unrolled", "smd"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cases", nargs="+", help="Run only these fixture names")
    for name, path in {"archive": "artifacts_archive/v60", "people": "artifacts_archive/v53", "garments": "data/garments_v60",
                       "weights": ".cache/v4-fashn-weights", "source": ".cache/fashn-src/src/fashn_vton",
                       "adapter": "artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors"}.items():
        cli.add_argument(f"--{name}", type=Path, default=Path(path))
    args = cli.parse_args()
    if args.mode != "stage" and sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Unexpected Base Teacher SHA-256")
    rows = fixtures(args, read_lines(args.archive / PLAN))
    if args.cases:
        rows = [row for row in rows if row[0] in args.cases]
        if {row[0] for row in rows} != set(args.cases):
            raise ValueError("Unrecognized fixture name")
    if args.mode == "stage":
        stage(args, rows)
    else:
        with torch.inference_mode():
            render(args, rows)
