"""Local native FASHN reference, with matched seeds and resumable per-case receipts."""

import argparse
from contextlib import contextmanager
from hashlib import sha256 as digest
from io import BytesIO
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from engine.livemirror_engine import sized_maps
from training.agnostic_v53 import apache2_clothing_agnostic_v53, visible_roi_v53
from training.archive import read_lines, sha256, write_json
from training.evaluate_agnostic_v52 import prepare
from training.evaluate_agnostic_v52 import psnr
from training.evaluate_agnostic_v53 import compose
from training.fashn_v15 import BASE_SHA256, FashnV15, NATIVE, upstream
from training.garment_shape_v60 import garment_shape, structured_old_clothes
from training.plan_pairs_v60 import PLAN
from training.real_sources_v31 import SemanticParser
from training.teacher_preprocessing_v60 import flat_lay, garment_canvas, person_condition


PRIMARY = (4, 7, 8, 19, 23, 32, 35, 38, 50, 56, 59, 63, 18, 29, 46, 52)
CONTROLS = (3, 12, 24, 27)
VARIANTS = {
    "R1": (30, True), "R2": (30, False), "R3": (20, True), "R4": (20, False), "R5": (30, True),
}


@contextmanager
def numpy_seed_compatibility():
    """Pass the original 63-bit seed to PyTorch; NumPy's legacy API accepts 32 bits."""
    seed = np.random.seed
    with patch.object(np.random, "seed", lambda value: seed(int(value) % (2**32))):
        yield


def save_noise(path, values):
    if not values:
        raise RuntimeError("No upstream starting noise was recorded")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.save(stream, values[0], allow_pickle=False)
    temp.replace(path)


def noise_hash(values):
    if not values:
        raise RuntimeError("No upstream starting noise was recorded")
    stream = BytesIO()
    np.save(stream, values[0], allow_pickle=False)
    return digest(stream.getbuffer()).hexdigest()


@contextmanager
def record_starting_noise(values):
    original = torch.randn

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        if tuple(result.shape) == (1, 3, *NATIVE) and not values:
            values.append(result.detach().cpu().float().numpy())
        return result

    with patch.object(torch, "randn", record):
        yield


def open_image(path, mode):
    with Image.open(path) as image:
        return image.convert(mode)


def place_exact_rope_on_cpu(pipeline):
    # The pinned upstream implementation constructs float64 on ids.device.
    # MPS rejects that dtype before the standard operator fallback can run.
    # Run the same upstream module on CPU, keeping its original float64 math.
    embedder = pipeline.tryon_model.pe_embedder
    embedder.register_forward_pre_hook(lambda _module, args: (args[0].cpu(),))
    embedder.register_forward_hook(lambda _module, _args, output: output.to(pipeline.device))


def person_inputs(archive, people, garments):
    cached = json.loads((archive / "evaluations/offline-calibration-final/metrics.json").read_text())["cases"]
    assignments = {row["sample_id"]: row for row in read_lines(archive / PLAN)}
    for index in PRIMARY + CONTROLS:
        row = assignments[cached[index]["sample_id"]]
        person, garment = people / row["pair"] / "person.png", garments / row["garment_path"]
        if sha256(person) != row["input_sha256"] or sha256(garment) != row["garment_sha256"]:
            raise ValueError(f"Preserved comparison inputs changed for case {index}")
        yield index, row, person, garment


def paste_raw(case, generated):
    rgb = case["rgb"].copy()
    left, top, right, bottom = case["roi"]
    rgb[top:bottom, left:right] = np.asarray(generated)
    return rgb


def composite_for_reference(code, case, raw, generated, parser, raw_maps):
    if code == "R4":
        return compose(case, generated, parser)
    # Keep the official model's generated garment expansion on maskless renders.
    # Keep the original V5.3 identity and hand exclusions on every reference.
    left, top, right, bottom = case["roi"]
    region = np.s_[top:bottom, left:right]
    garment = raw_maps[region][..., 4] >= .35
    expanded = cv2.dilate(garment.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)).astype(bool)
    merged = {**case, "mask": case["mask"] | expanded}
    output, alpha, _, qc = compose(merged, generated, parser)
    # Report raw background against the same source-scene pixels for every mode.
    scene = case["old_maps"][..., 0] >= .90
    scene[region] &= ~case["mask"]
    qc["raw_background_psnr_db"] = psnr(case["rgb"], raw, scene)
    qc["background_psnr_db"] = psnr(case["rgb"], output, scene)
    return output, alpha, merged["mask"], qc


def change_metrics(case, output, maps):
    source = case["rgb"]
    old = case["old_maps"]
    face = old[..., 3] >= .55
    person = old[..., 1:].sum(axis=-1) >= .5
    new_person = maps[..., 1:].sum(axis=-1) >= .5
    return {"face_pixels": int(face.sum()), "face_psnr_db": psnr(source, output, face) if face.any() else None,
            "person_silhouette_iou": float((person & new_person).sum() / max(1, (person | new_person).sum()))}


def record_tiles(directory, code, records, col_labels):
    from training.audit_v60_calibration import tile

    panel = Image.new("RGB", (1200, len(records)*170 + 28), "#181b21")
    draw = ImageDraw.Draw(panel)
    for index, name in enumerate(col_labels):
        draw.text((index*300+8, 7), name, fill="white")
    for row, (case_id, person, garment, files) in enumerate(records):
        y = 28 + 170*row
        for col, path in enumerate((garment, person, *files)):
            panel.paste(tile(open_image(path, "RGBA") if col == 0 else open_image(path, "RGB")), (col*300, y))
        draw.text((8, y+146), f"{case_id:02d}", fill="white")
    panel.save(directory / f"{code}-overview.jpg", quality=90)


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if sha256(args.weights / "model.safetensors") != BASE_SHA256:
        raise ValueError("Unexpected Base Teacher SHA-256")
    sys.path.insert(0, str(args.source.resolve().parent))
    sys.path.append(str(args.parser_packages.resolve()))
    from fashn_vton import TryOnPipeline
    from engine.fashn_mlx import MlxFashn, local_pose_detector

    inputs = [item for item in person_inputs(args.archive, args.people, args.garments)
              if args.cases is None or item[0] in args.cases]
    args.output.mkdir(parents=True, exist_ok=True)
    args.output.joinpath("reference-pipeline.sha256").write_text(sha256(args.source / "pipeline.py") + "\n")
    parser = SemanticParser()
    _, pose, _ = upstream(str(args.source))
    prep_model = FashnV15.__new__(FashnV15)
    prep_model.shape = NATIVE
    prep_model.pad_mode = "white_replicate"
    prep_model.detector = local_pose_detector(pose, args.weights)
    prep_model.draw_pose = pose.draw_pose
    load_started = perf_counter()
    if any(code in ("R4", "R5") for code in args.variants):
        import mlx.core as mx

        runtime = MlxFashn(args.weights, open_image(inputs[0][3], "RGBA"), str(args.source),
                           load_pose_detector=False, shape=NATIVE, dtype=mx.bfloat16 if args.mlx_bf16 else mx.float16)
        if "R5" in args.variants:
            from training.teacher_v60_reference_mlx import OfficialMLX
            official_mlx = OfficialMLX(runtime, args.weights)
    else:
        runtime = TryOnPipeline(str(args.weights), device=args.device)
        if args.dtype == "bf16":
            runtime.inference_dtype = torch.bfloat16
            runtime.tryon_model.to(dtype=runtime.inference_dtype)
            if args.device == "mps":
                torch.mps.empty_cache()
        print(f"Official pipeline loaded in {perf_counter()-load_started:.2f}s, dtype={runtime.inference_dtype}", flush=True)
        if tuple(runtime.tryon_model.input_shape) != NATIVE:
            raise ValueError("Upstream pipeline did not load its native 864×576 canvas")
        if args.device == "mps":
            place_exact_rope_on_cpu(runtime)
            print("Exact upstream float64 RoPE on CPU; sampling stays on MPS", flush=True)
    for code in args.variants:
        done = []
        seconds = []
        for index, row, person, garment in inputs:
            directory = args.output / f"case-{index:02d}"
            directory.mkdir(exist_ok=True)
            receipt, raw_path, final_path = (directory / f"{code}{suffix}" for suffix in (".json", "-raw.png", "-composite.png"))
            noise_path = (args.noise_reference / directory.name if args.noise_reference is not None else directory) / "R1-noise.npy"
            if not receipt.is_file():
                print(f"START {code} case={index:02d} {row['garment_category']}", flush=True)
                started = perf_counter()
                rgb = np.asarray(open_image(person, "RGB"))
                cloth = open_image(garment, "RGBA")
                keypoints = np.load(person.with_name("pose33.npy"), allow_pickle=False)
                case = prepare(rgb, parser, lambda _: keypoints, prep_model, str(args.source),
                               select_roi=visible_roi_v53, make_agnostic=apache2_clothing_agnostic_v53)
                left, top, right, bottom = case["roi"]
                region = rgb[top:bottom, left:right]
                num_timesteps, segmentation_free = VARIANTS[code]
                prepared_at = perf_counter()
                if code == "R4":
                    import mlx.core as mx

                    frame, hint, active = person_condition(case, NATIVE, replicate=True)
                    tokens = runtime.garment_tokens(garment_canvas(cloth, NATIVE, white=True))
                    starting_noise = np.load(noise_path, allow_pickle=False)
                    starting_noise_hash = sha256(noise_path)
                    noise = mx.array(starting_noise.transpose(0, 2, 3, 1), dtype=mx.float16)
                    schedule = runtime.utils.get_rf_schedule(num_steps=num_timesteps, mu=1.5)
                    result = runtime.euler(noise, runtime.pixels(frame[None]), runtime.pixels(hint[None]), schedule,
                                           garment=tokens, guidance=1.5)
                    output = torch.from_numpy(np.array(result)).permute(0, 3, 1, 2)
                    if not torch.isfinite(output).all():
                        raise FloatingPointError("MLX native V6 output contained non-finite pixels")
                    generated = FashnV15.images(output, [active], [region.shape[:2]])[0]
                else:
                    values = []
                    with numpy_seed_compatibility(), record_starting_noise(values):
                        pipeline = official_mlx if code == "R5" else runtime
                        if code == "R5":
                            pipeline.noise = np.load(noise_path, allow_pickle=False)
                        generated = pipeline(Image.fromarray(region), flat_lay(cloth, tight=args.tight_alpha),
                                             category="tops", garment_photo_type="flat-lay",
                                             num_timesteps=num_timesteps, seed=row["seed"], segmentation_free=segmentation_free).images[0]
                    if code == "R1":
                        save_noise(noise_path, values)
                    starting_noise_hash = sha256(noise_path) if code == "R5" else noise_hash(values)
                    if generated.size != (region.shape[1], region.shape[0]):
                        generated = generated.resize((region.shape[1], region.shape[0]), Image.Resampling.BICUBIC)
                rendered_at = perf_counter()
                raw_rgb = paste_raw(case, generated)
                raw_maps = sized_maps(parser(raw_rgb), (rgb.shape[1], rgb.shape[0]))
                composite, _, _, qc = composite_for_reference(code, case, raw_rgb, generated, parser, raw_maps)
                comp_maps = sized_maps(parser(composite), (rgb.shape[1], rgb.shape[0]))
                shape = {stage: garment_shape(case, maps, row["garment_category"])
                         for stage, maps in (("raw", raw_maps), ("composite", comp_maps))}
                old_clothes = case["old_maps"][..., 4] >= .5
                structured_residue = {stage: structured_old_clothes(rgb, new, old_clothes)
                                      for stage, new in (("raw", raw_rgb), ("composite", composite))}
                Image.fromarray(raw_rgb).save(raw_path)
                Image.fromarray(composite).save(final_path)
                generated.save(directory / f"{code}-raw-roi.png")
                record = {"case": index, "control": index in CONTROLS, "variant": code, "seed": row["seed"],
                          "input_sha256": row["input_sha256"], "garment_sha256": row["garment_sha256"],
                          "category": row["garment_category"], "canvas_hw": NATIVE, "roi_ltrb": case["roi"],
                          "steps": num_timesteps, "guidance": 1.5, "skip_cfg_last_n_steps": 1,
                          "tight_alpha_bbox": args.tight_alpha,
                          "segmentation_free": segmentation_free,
                          "dtype": ("bf16" if args.mlx_bf16 else "fp16") if code in ("R4", "R5") else str(runtime.inference_dtype),
                          "device": "mlx" if code in ("R4", "R5") else args.device,
                          "cpu_fallback": ["upstream_float64_rope"] if code in ("R1", "R2", "R3") and args.device == "mps" else [],
                          "mps_allocated_bytes_after": torch.mps.current_allocated_memory() if code in ("R1", "R2", "R3") and args.device == "mps" else None,
                          "mps_driver_bytes_after": torch.mps.driver_allocated_memory() if code in ("R1", "R2", "R3") and args.device == "mps" else None,
                          "preparation_seconds": prepared_at-started, "model_and_upstream_preprocess_seconds": rendered_at-prepared_at,
                          "total_seconds": perf_counter()-started, "rss_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          "raw_sha256": sha256(raw_path), "composite_sha256": sha256(final_path),
                          "starting_noise_sha256": starting_noise_hash,
                          "qc": qc, "shape_evidence": shape, "structured_old_clothes_ratio": structured_residue,
                          "identity_and_body": {"raw": change_metrics(case, raw_rgb, raw_maps),
                                                "composite": change_metrics(case, composite, comp_maps)}}
                write_json(receipt, record)
            else:
                record = json.loads(receipt.read_text())
                if record["raw_sha256"] != sha256(raw_path) or record["composite_sha256"] != sha256(final_path):
                    raise ValueError(f"A saved output changed for {code} case {index}")
            done.append((index, person, garment, (raw_path, final_path)))
            seconds.append(record["total_seconds"])
            print(f"DONE {code} case={index:02d} elapsed={record['total_seconds']:.2f}s "
                  f"ETA_this_mode_minutes={(len(inputs)-len(done))*float(np.median(seconds))/60:.1f}", flush=True)
            record_tiles(args.output, code, done, ("Garment", "Person", "Raw output", "Composited"))
            write_json(args.output / f"{code}-progress.json", {"completed": len(done), "expected": len(inputs),
                       "median_total_seconds": float(np.median(seconds)), "cases": [item[0] for item in done]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=Path("artifacts_archive/v60"))
    cli.add_argument("--people", type=Path, default=Path("artifacts_archive/v53"))
    cli.add_argument("--garments", type=Path, default=Path("data/garments_v60"))
    cli.add_argument("--weights", type=Path, default=Path(".cache/v4-fashn-weights"))
    cli.add_argument("--source", type=Path, default=Path(".cache/fashn-src/src/fashn_vton"))
    cli.add_argument("--parser-packages", type=Path, default=Path(".cache/v60/upstream-parser"))
    cli.add_argument("--output", type=Path, default=Path("artifacts_archive/v60/evaluations/teacher-native-reference"))
    cli.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), required=True)
    cli.add_argument("--cases", nargs="+", type=int, choices=PRIMARY + CONTROLS)
    cli.add_argument("--device", choices=("mps", "cpu"), default="mps")
    cli.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32", help="Select PyTorch model and sampling precision")
    cli.add_argument("--mlx-bf16", action="store_true", help="Optional same-dtype R5 reference probe")
    cli.add_argument("--noise-reference", type=Path, help="Read recorded R1 noise from the completed main evaluation")
    cli.add_argument("--tight-alpha", action="store_true", help="Crop product alpha for the separate follow-up comparison")
    parser_args = cli.parse_args()
    if any(code in ("R4", "R5") for code in parser_args.variants) and any(code in ("R1", "R2", "R3") for code in parser_args.variants):
        cli.error("Run PyTorch and MLX in separate processes to limit unified memory use")
    if parser_args.tight_alpha and (parser_args.output.name == "teacher-native-reference" or tuple(parser_args.variants) != ("R1",)):
        cli.error("Tight alpha is an R1 diagnostic with its own output directory")
    if (parser_args.mlx_bf16 or parser_args.noise_reference is not None) and (
            parser_args.output.name == "teacher-native-reference" or tuple(parser_args.variants) != ("R5",)
            or parser_args.noise_reference is None):
        cli.error("Matched-precision R5 needs the main noise reference and a separate output directory")
    with torch.inference_mode():
        run(parser_args)
