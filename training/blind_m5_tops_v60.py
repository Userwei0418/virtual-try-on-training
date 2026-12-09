"""Open the fixed 20-garment subset only after a visually cleared development checkpoint."""

import argparse
from collections import defaultdict
from hashlib import sha256 as digest
from pathlib import Path
from random import Random
from statistics import median

import cv2
import lpips
import mlx.core as mx
import numpy as np
from PIL import Image
import torch

from engine.livemirror_engine import body_context, sized_maps
from training.archive import read_lines, sha256, write_json
from training.eval_m5_tops_v60 import BASELINE, generate, model_and_preprocessor, read
from training.evaluate_agnostic_v52 import crop_points
from training.evaluate_hybrid_v60 import panel
from training.evaluate_teacher_v60_reference import composite_for_reference, open_image, paste_raw
from training.fashn_v15 import BASE_SHA256, FAST
from training.garment_shape_v60 import garment_shape
from training.garments_v60 import active_catalog
from training.prepare_webcam_v50 import PHOTOGRAPH_LICENSES, original_bounds, source_crops
from training.resume_v60_inputs import people_split, write_jsonl
from training.teacher_factory import PoseReader
from training.teacher_v60 import fidelity


def blind_assignments(archive, garments, output):
    catalog = [row for row in active_catalog(garments) if row["split"] == "heldout"]
    if len(catalog) != 44:
        raise ValueError("Blind audit expects the 44 frozen final garments")
    rng = Random(60612208)
    groups = defaultdict(list)
    for cloth in sorted(catalog, key=lambda row: row["garment_id"]):
        groups[cloth["category"]].append(cloth)
    for rows in groups.values():
        rng.shuffle(rows)
    chosen = [items[i] for i in range(max(map(len, groups.values())))
              for items in groups.values() if i < len(items)][:20]
    people = sorted([row for row, _ in people_split(Path.cwd()) if row["v60_role"] == "final_holdout"],
                    key=lambda row: row["sample_id"])
    rng.shuffle(people)
    parents = {row["sample_id"]: (row, parent, pose) for row, parent, pose in source_crops(archive.parent)}
    used = set()
    detector = PoseReader()
    persons = []
    for row in people:
        if row["sample_id"] not in parents or row["job_id"] in used:
            continue
        source, path, landmarks = parents[row["sample_id"]]
        if source["source_kind"] != "licensed_photo" or source["license"] not in PHOTOGRAPH_LICENSES:
            continue
        if sha256(path) != row["parent_sha256"]:
            raise ValueError(f"Held-out portrait differs: {row['sample_id']}")
        original = open_image(path, "RGB")
        bounds = original_bounds(source, original.size)
        person = original.crop(bounds)
        if landmarks is None:
            points = detector(np.asarray(person))
        else:
            points = crop_points(np.load(landmarks, allow_pickle=False), bounds, *original.size)
        if points is None or not body_context(points, *person.size)["half_body_supported"]:
            continue
        persons.append((row, person, points, bounds))
        used.add(row["job_id"])
        if len(persons) == len(chosen):
            break
    if len(persons) != len(chosen):
        raise ValueError("Fewer than 20 independent pose-valid final portraits")
    assignments = []
    for index, (garment, (person, rgb, points, bounds)) in enumerate(zip(chosen, persons, strict=True), 1):
        name = f"blind-{index:02d}"
        target = output / name
        target.mkdir(exist_ok=True)
        path = garments / garment["path"]
        if sha256(path) != garment["sha256"]:
            raise ValueError(f"Held-out garment differs: {garment['garment_id']}")
        rgb.save(target / "person.png")
        np.save(target / "pose.npy", points, allow_pickle=False)
        open_image(path, "RGBA").save(target / "garment.png")
        identifier = digest(f"{person['sample_id']}:{garment['garment_id']}".encode()).hexdigest()
        assignments.append({"name": name, "garment_id": garment["garment_id"], "category": garment["category"],
            "garment_sha256": garment["sha256"], "person_id": person["sample_id"], "parent_sha256": person["parent_sha256"],
            "person_crop_ltrb": bounds, "image_sha256": sha256(target / "person.png"), "pose_sha256": sha256(target / "pose.npy"),
            "staged_garment_sha256": sha256(target / "garment.png"), "source_url": person.get("source_url"),
            "license": person.get("license"), "attribution": person.get("attribution"),
            "garment_license": garment.get("license"), "garment_source": garment.get("source"),
            "seed": int(identifier[:16], 16) % (2**63-1)})
    write_jsonl(output / "assignments.jsonl", assignments)
    write_json(output / "split.json", {"opened": len(assignments), "left_sealed": len(catalog)-len(assignments),
        "assignment_sha256": sha256(output / "assignments.jsonl")})
    return assignments


@torch.inference_mode()
def blind(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    selection = read(args.authorization)
    if (not selection["dev_visual_passed"] or selection["ema_sha256"] != sha256(args.adapter)
            or selection.get("rope_scale", 1.) != args.candidate_rope_scale
            or sha256(args.weights / "model.safetensors") != BASE_SHA256):
        raise ValueError("Need the visually approved, hash-verified dev winner for the blind stage")
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = args.output / "assignments.jsonl"
    rows = read_lines(ledger) if ledger.exists() else blind_assignments(args.archive, args.garments, args.output)
    if len(rows) != 20 or sha256(ledger) != read(args.output / "split.json")["assignment_sha256"]:
        raise ValueError("Blind assignments changed")
    metric = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
    results = {}
    modes = {"step1250": (BASELINE, 1.), "candidate": (args.adapter, args.candidate_rope_scale)}
    if args.matched_rope_control and args.candidate_rope_scale != 1.:
        modes["step1250_matched"] = (BASELINE, args.candidate_rope_scale)
    for mode, (adapter, rope_scale) in modes.items():
        adapter_hash = sha256(adapter)
        default = open_image(args.output / rows[0]["name"] / "garment.png", "RGBA")
        runtime, prep, parser = model_and_preprocessor(args, default, FAST, adapter, rope_scale=rope_scale)
        results[mode] = []
        for row in rows:
            folder = args.output / row["name"]
            files = {"person.png": row["image_sha256"], "pose.npy": row["pose_sha256"], "garment.png": row["staged_garment_sha256"]}
            if any(sha256(folder / key) != expected for key, expected in files.items()):
                raise ValueError(f"Blind input changed: {row['name']}")
            receipt_path = folder / f"{mode}.json"
            if receipt_path.exists():
                receipt = read(receipt_path)
                if (receipt["adapter_sha256"] != adapter_hash or receipt.get("rope_scale", 1.) != rope_scale
                        or receipt["image_sha256"] != sha256(folder / f"{mode}.png")):
                    raise ValueError(f"Blind result changed: {receipt_path}")
            else:
                person = open_image(folder / "person.png", "RGB")
                cloth = open_image(folder / "garment.png", "RGBA")
                points = np.load(folder / "pose.npy", allow_pickle=False)
                case = prep.prepare(np.asarray(person), points, row["category"], preserve_hem=True)
                roi, seconds, fingerprint = generate(runtime, prep, case, cloth, row["seed"], FAST)
                raw = paste_raw(case, roi)
                maps = sized_maps(parser(raw), person.size)
                final, _, _, qc = composite_for_reference("R4" if case["contour_erasure"] else "R1", case, raw, roi, parser, maps)
                shape = garment_shape(case, maps, row["category"])
                left, top, right, bottom = case["roi"]
                region = np.s_[top:bottom, left:right]
                try:
                    perceptual, color = fidelity(raw[region], maps[region][..., 4] >= .55, cloth, metric, "cpu")
                except ValueError:
                    perceptual = color = None
                Image.fromarray(final).save(folder / f"{mode}.png")
                receipt = {"name": row["name"], "adapter_sha256": adapter_hash, "conditioning_sha256": fingerprint,
                           "canvas_hw": list(FAST), "rope_scale": rope_scale,
                           "image_sha256": sha256(folder / f"{mode}.png"), "model_seconds": seconds, "qc": qc,
                           "garment_lpips": perceptual, "garment_delta_e": color, "shape": shape}
                write_json(receipt_path, receipt)
                mx.clear_cache()
            results[mode].append(receipt)
            print(f"{mode} {row['name']} {receipt['model_seconds']:.2f}s", flush=True)
        del runtime, prep, parser
        mx.clear_cache()
    for first in range(0, 20, 5):
        panel(args.output, [row["name"] for row in rows[first:first+5]], f"blind-{first+1:02d}-{first+5:02d}.jpg",
              (("Garment", "garment.png"), ("Person", "person.png"), ("Step-1250", "step1250.png"), ("Candidate", "candidate.png")))
    write_json(args.output / "metrics.json", results)
    measured = {}
    for name, baseline in results.items():
        if name == "candidate":
            continue
        pairs = list(zip(baseline, results["candidate"], strict=True))
        if any((a["name"], a["conditioning_sha256"]) != (b["name"], b["conditioning_sha256"]) for a, b in pairs):
            raise ValueError("Blind run must use identical input conditioning and noise")
        scores = [(a["garment_lpips"], b["garment_lpips"]) for a, b in pairs
                  if a["garment_lpips"] is not None and b["garment_lpips"] is not None]
        measured[name] = {"pairs": len(pairs), "measurable_pairs": len(scores),
            "baseline_garment_lpips": median([a for a, _ in scores]) if scores else None,
            "candidate_garment_lpips": median([b for _, b in scores]) if scores else None,
            "median_paired_delta": median([b-a for a, b in scores]) if scores else None,
            "candidate_lpips_wins": sum(b < a for a, b in scores)}
    write_json(args.output / "paired-metrics.json", {"metric_reference": "flat-lay garment crop",
        "canvas_hw": list(FAST), "candidate_rope_scale": args.candidate_rope_scale, "comparisons": measured,
        "by_mode": {name: {"median_model_seconds": median(row["model_seconds"] for row in cases),
            "nonzero_face_alpha": sum(row["qc"]["face_alpha"] != 0 for row in cases),
            "nonzero_top_black_wedge": sum(row["qc"]["top_black_wedge_pixels"] != 0 for row in cases)}
            for name, cases in results.items()}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--authorization", type=Path, required=True, help="Verified dev visual decision and EMA checksum")
    cli.add_argument("--adapter", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--candidate-rope-scale", type=float, choices=(1., 1.5), default=1.)
    cli.add_argument("--matched-rope-control", action="store_true", help="Also evaluate Step-1250 on the candidate's RoPE grid")
    for name, path in {"weights": ".cache/v4-fashn-weights", "source": ".cache/fashn-src/src/fashn_vton",
                       "archive": "artifacts_archive/v60", "garments": "data/garments_v60"}.items():
        cli.add_argument(f"--{name}", type=Path, default=Path(path))
    blind(cli.parse_args())
