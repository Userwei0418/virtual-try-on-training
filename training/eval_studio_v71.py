"""Freeze the V7.1 development cases and evaluate adapters without opening holdouts."""

import argparse
from hashlib import sha256 as digest
from pathlib import Path
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch

from training.archive import sha256, write_json
from training.archive_sense_v71 import compressed_archive
from training.evaluate_u1pro_v71 import read_json, save_png
from training.eval_m5_tops_v60 import eval_dev
from training.train_studio_v71 import BRANCHES, FAST_INITIAL, INITIAL_HASHES, SOURCE, hardware_guard
from training.v71_training_data import OUTPUT, WEIGHTS, approved_rows, extract_verified

FIXTURES = Path(".cache/v71/studio-eval")
DEV = Path("artifacts_archive/v60/evaluations/hybrid-dev18")
FAST_REFERENCE = Path("artifacts_archive/v60/evaluations/dual-adapters/posed-dev/0400")
FAST_REFERENCE_METRIC_SHA256 = "4733a118aa1323aa8f48331db6755f32352c61c5da7483d60b0303942b5e4a87"
FLOW_REFERENCE = Path(".cache/v70a3/final/hd-source-layers.npz")
FLOW_SHA = "2043d49913687b5a98891994ce9be04485b50be45e16fa259a18a08cf1999068"
DEV_IDS = tuple(f"dev-{i:02d}" for i in range(1, 19))
HARD_CASES = {
    "sleeve-dev-02": "Long sleeves to shorter sleeves",
    "collar-v70a3": "V7.0-A.3 desktop high collar to crew neck",
    "print-dev-14": "Chest lettering with foreground occluders",
    "sleeve-dev-18": "Striped long sleeves to sleeveless",
}
DEV_FILES = ("inputs.json", "wider-source.png", "source-pose33.npy", "garment.png", "teacher.json",
             "teacher-raw.png", "student3.json", "student3-raw.png", "student3-composite.png")
LPIPS_GATE = .3262
MAX_RESIDUE_DELTA = .02


def copy_file(source, destination):
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Missing regular approved fixture {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def prepare_fixtures(root, bundle):
    """Copy only the authorized dev set and public Flow frame into a portable bundle."""
    from engine.evaluate_experience_v70 import desk_capture
    from engine.realtime_server import GARMENT
    from training.curate_sense_batch_v71 import isolated_people

    rows, _ = approved_rows()
    _, metadata, _ = isolated_people()
    dev_ids = {item["garment_id"] for item in metadata}
    if len(metadata) != 18 or dev_ids & {row["garment_id"] for row in rows}:
        raise ValueError("Unexpected dev garment or a train/dev overlap")
    if sha256(FAST_REFERENCE / "metrics.json") != FAST_REFERENCE_METRIC_SHA256:
        raise ValueError("Historical Update-400 dev reference changed")
    if sha256(FLOW_REFERENCE) != FLOW_SHA:
        raise ValueError("Expected only the pinned non-private V7.0-A.3 Flow frame")
    allowed = set()
    for name in DEV_IDS:
        before = DEV / name
        item = read_json(before / "inputs.json")
        if item["name"] != name or item["split"] != "unseen_eval" or item["garment_id"] not in dev_ids:
            raise ValueError(f"Unexpected development fixture: {name}")
        golden = read_json(FAST_REFERENCE / name / "result.json")
        if (golden["adapter_sha256"] != INITIAL_HASHES["fast"] or golden["seed"] != item["seed"]
                or sha256(FAST_REFERENCE / name / "student.png") != golden["output_sha256"]):
            raise ValueError(f"Historical Update-400 output changed: {name}")
        for file in DEV_FILES:
            target = Path("evaluations/hybrid-dev18") / name / file
            copy_file(before / file, root / target)
            allowed.add(target)
        for file in ("student.png", "result.json"):
            target = Path("golden/fast") / name / file
            copy_file(FAST_REFERENCE / name / file, root / target)
            allowed.add(target)
    metric = Path("golden/fast/metrics.json")
    copy_file(FAST_REFERENCE / "metrics.json", root / metric)
    allowed.add(metric)

    for name, dev in (("sleeve-dev-02", "dev-02"), ("print-dev-14", "dev-14"), ("sleeve-dev-18", "dev-18")):
        source = root / "evaluations/hybrid-dev18" / dev
        item = read_json(source / "inputs.json")
        target = Path("hard") / name
        for before, after in (("wider-source.png", "source.png"), ("source-pose33.npy", "pose.npy"), ("garment.png", "garment.png")):
            copy_file(source / before, root / target / after)
            allowed.add(target / after)
        write_json(root / target / "case.json", {"seed": item["seed"], "category": item["garment_category"],
                    "description": HARD_CASES[name], "provenance": dev})
        allowed.add(target / "case.json")

    target = Path("hard/collar-v70a3")
    (root / target).mkdir(parents=True, exist_ok=True)
    with np.load(FLOW_REFERENCE, allow_pickle=False) as frame:
        rgb, points = frame["rgb"], frame["points"]
    desk = desk_capture(rgb, points)
    if desk is None:
        raise ValueError("The public Flow frame no longer supports the pinned desktop crop")
    save_png(Image.fromarray(desk[0]), root / target / "source.png")
    np.save(root / target / "pose.npy", desk[1], allow_pickle=False)
    copy_file(GARMENT, root / target / "garment.png")
    write_json(root / target / "case.json", {"seed": 90210, "category": "tshirt",
                "description": HARD_CASES["collar-v70a3"], "provenance": "non-private V7.0-A.3 Flow crop",
                "frozen_source_sha256": FLOW_SHA})
    allowed.update(target / file for file in ("source.png", "pose.npy", "garment.png", "case.json"))
    entries = {str(relative): sha256(root / relative) for relative in sorted(allowed)}
    lock = {"schema": 1, "dev_ids": DEV_IDS, "hard_ids": list(HARD_CASES), "heldout_image_reads": 0, "files": entries}
    write_json(root / "fixture-manifest.json", lock)
    if bundle is not None:
        bundle.mkdir(parents=True, exist_ok=True)
        archive = bundle / "v71-studio-evaluation.tar.zst"
        path = archive.with_suffix(".tmp")
        members = set(entries) | {"fixture-manifest.json"}
        with compressed_archive(path) as output:
            for name in sorted(members):
                output.add(root / name, arcname=name, recursive=False)
        path.replace(archive)
        write_json(bundle / "evaluation-transfer.json", {"archive": archive.name, "sha256": sha256(archive),
                    "manifest_sha256": sha256(root / "fixture-manifest.json"), "files": entries | {
                        "fixture-manifest.json": sha256(root / "fixture-manifest.json")}, "heldout_image_reads": 0})
    print(f"Pinned {len(DEV_IDS)} dev and {len(HARD_CASES)} hard fixtures; {len(entries)} files verified.", flush=True)


def hydrate(root, bundle):
    receipt = read_json(bundle / "evaluation-transfer.json")
    archive = bundle / receipt["archive"]
    if sha256(archive) != receipt["sha256"] or receipt["heldout_image_reads"] != 0:
        raise ValueError("The development bundle has changed")
    extract_verified(archive, receipt["files"], root)
    verify_fixtures(root)


def verify_fixtures(root):
    lock = read_json(root / "fixture-manifest.json")
    if (lock["dev_ids"] != list(DEV_IDS) or lock["hard_ids"] != list(HARD_CASES)
            or lock["heldout_image_reads"] != 0):
        raise ValueError("Expected only the pinned development and difficult fixtures")
    expected = {f"evaluations/hybrid-dev18/{name}/{file}" for name in DEV_IDS for file in DEV_FILES}
    expected |= {f"golden/fast/{name}/{file}" for name in DEV_IDS for file in ("student.png", "result.json")}
    expected |= {f"hard/{name}/{file}" for name in HARD_CASES for file in ("source.png", "pose.npy", "garment.png", "case.json")}
    expected.add("golden/fast/metrics.json")
    if set(lock["files"]) != expected or any(sha256(root / name) != checksum for name, checksum in lock["files"].items()):
        raise ValueError("Development fixture checksum mismatch")
    if lock["files"]["golden/fast/metrics.json"] != FAST_REFERENCE_METRIC_SHA256:
        raise ValueError("Wrong Update-400 comparison reference")
    return lock


def jobs(root):
    for name in DEV_IDS:
        folder = root / "evaluations/hybrid-dev18" / name
        meta = read_json(folder / "inputs.json")
        yield name, {**meta, "garment_sha256": sha256(folder / "garment.png")}, folder / "wider-source.png", folder / "garment.png"


def source_metrics(root, output, baseline):
    """Compare face pixel identity and retained material on identical pose masks."""
    from engine.livemirror_engine import sized_maps
    from training.experience_v70 import localized_erasure, sleeve_type
    from training.garment_shape_v60 import structured_old_clothes
    from training.real_sources_v31 import SemanticParser

    parser = SemanticParser()
    evaluations = []
    for name, row, person, garment in jobs(root):
        with Image.open(person) as original, Image.open(garment) as flat:
            source = np.asarray(original.convert("RGB"))
            sleeve = sleeve_type(flat, row["garment_category"])
            size = original.size
        with Image.open(baseline / name / "student.png") as old, Image.open(output / name / "student.png") as new:
            images = [np.asarray(item.convert("RGB")) for item in (old, new)]
        maps = sized_maps(parser(source), size)
        face = (maps[..., 3] >= .65) & (maps[..., 3] > maps[..., 4])
        old_clothes = localized_erasure(maps.transpose(2, 0, 1), np.load(person.with_name("source-pose33.npy"), allow_pickle=False),
                                        face, sleeve)
        retained = [structured_old_clothes(source, image, old_clothes) for image in images]
        changes = [int(np.any(image[face] != source[face], axis=-1).sum()) for image in images]
        delta = retained[1]-retained[0] if None not in retained else None
        report = {"name": name, "source_face_core_pixels": int(face.sum()), "face_changed_pixels": changes,
                  "old_sleeve_residue": retained, "old_sleeve_residue_delta": delta,
                  "face_regression": changes[1]>changes[0], "old_sleeve_regression": delta is not None and delta>MAX_RESIDUE_DELTA}
        evaluations.append(report)
    return evaluations


def compare(args):
    hardware_guard()
    verify_fixtures(args.fixtures)
    shape, scale, _ = BRANCHES[args.branch]
    evaluation = SimpleNamespace(archive=args.fixtures, output=args.output, weights=args.weights, source=args.source,
                                 adapter=args.adapter, steps=3, canvas="serving" if args.branch == "fast" else "native",
                                 rope_scale=scale, preserve_hem=args.branch == "fast", cache_limit_mib=1024)
    eval_dev(evaluation, list(jobs(args.fixtures)))
    if args.baseline is not None:
        old = read_json(args.baseline / "metrics.json")
        new = read_json(args.output / "metrics.json")
        if new["canvas_hw"] != list(shape) or not (new["complete"] and old["complete"]):
            raise ValueError("The paired metrics require both complete evaluations")
        for before, after in zip(old["cases"], new["cases"], strict=True):
            fields = ("name", "seed", "canvas_hw", "steps", "rope_scale", "preserve_hem", "conditioning_sha256", "teacher_raw_sha256")
            if any(before[key] != after[key] for key in fields):
                raise ValueError(f"Different frozen conditions for {after['name']}")
        visual = source_metrics(args.fixtures, args.output, args.baseline)
        aggregate = new["aggregate_median"]
        issues = [row["name"] for row in visual if row["face_regression"] or row["old_sleeve_regression"]]
        threshold = min(LPIPS_GATE, old["aggregate_median"]["lpips"]) if args.branch == "fast" else None
        passed = (aggregate["face_alpha_nonzero"] == 0 and not issues
                  and (threshold is None or aggregate["lpips"] < threshold))
        write_json(args.output / "gate.json", {"automatic_gate_passed": passed, "lpips_gate": threshold,
                    "face_alpha_nonzero": aggregate["face_alpha_nonzero"], "regressions": issues, "cases": visual,
                    "heldout_image_reads": 0, "visual_signoff": "pending"})


def render_hard(args):
    """Use the current V7.0-A.3 compositor with fixed input and seed per adapter."""
    from engine.evaluate_experience_v70 import composite
    from engine.livemirror_engine import KeyframeRenderer
    from training.real_sources_v31 import SemanticParser

    hardware_guard()
    verify_fixtures(args.fixtures)
    shape, scale, _ = BRANCHES[args.branch]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    parser = SemanticParser()
    default = args.fixtures / "hard/collar-v70a3/garment.png"
    renderer = KeyframeRenderer(args.weights, args.adapter, str(args.source), default, shape=shape, device="mlx",
                                steps=3, hybrid_official=True, mlx_cache_limit_mib=1024, mlx_rope_scale=scale,
                                mlx_options={"layout": True, "quantize": True, "detector_compute": "gpu"},
                                experience_v70=True)
    renderer.semantic_parser = parser
    results = []
    try:
        renderer.warm_local()
        for index, name in enumerate(HARD_CASES):
            folder = args.fixtures / "hard" / name
            row = read_json(folder / "case.json")
            with Image.open(folder / "source.png") as image:
                source = np.asarray(image.convert("RGB"))
            points = np.load(folder / "pose.npy", allow_pickle=False)
            category = row["category"]
            renderer.garment_category = lambda _, category=category: category
            key = renderer.make(source, parser(source), points, row["seed"], index, garment=(name, folder / "garment.png"))
            dest = args.output / name
            dest.mkdir(parents=True, exist_ok=True)
            save_png(Image.fromarray(composite(source, key)), dest / "student.png")
            results.append({"name": name, "face_alpha": key.face_alpha, "sample_ms": key.sample_ms,
                            "output_sha256": sha256(dest / "student.png")})
    finally:
        renderer.close()
    write_json(args.output / "metrics.json", {"adapter_sha256": sha256(args.adapter), "shape_hw": list(shape),
                "complete": len(results)==len(HARD_CASES), "cases": results, "heldout_image_reads": 0})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "hydrate", "verify", "compare", "hard"))
    cli.add_argument("--fixtures", type=Path, default=FIXTURES)
    cli.add_argument("--bundle", type=Path, default=OUTPUT)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--branch", choices=tuple(BRANCHES), default="fast")
    cli.add_argument("--adapter", type=Path, default=FAST_INITIAL)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--weights", type=Path, default=WEIGHTS)
    cli.add_argument("--source", type=Path, default=SOURCE)
    args = cli.parse_args()
    if args.phase in {"compare", "hard"} and args.output is None:
        cli.error("--output is required for renders")
    phases = {"freeze": lambda: prepare_fixtures(args.fixtures, args.bundle),
              "hydrate": lambda: hydrate(args.fixtures, args.bundle), "verify": lambda: verify_fixtures(args.fixtures),
              "compare": lambda: compare(args), "hard": lambda: render_hard(args)}
    phases[args.phase]()


if __name__ == "__main__":
    main()
