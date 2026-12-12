"""Assemble and verify the V7.1 mixed-supervision Mac Studio dataset."""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import subprocess
import tarfile

import cv2
import numpy as np
from PIL import Image

from training.archive import read_lines, sha256, write_json
from training.curate_sense_batch_v71 import NATIVE as NATIVE_ARCHIVE, isolation_check
from training.evaluate_u1pro_v71 import EDITOR, JUDGE, V71, read_json
from training.fashn_v15 import BASE_SHA256
from training.resume_v60_inputs import write_jsonl
from training.run_sense_batch_v71 import BATCH, SEED, read_pinned_batch, verdict_passed

OUTPUT = V71 / "mac-studio"
WORK = Path(".cache/v71/batch80/endpoint")
UPSTREAM = ".cache/fashn-src/src/fashn_vton"
WEIGHTS = Path(".cache/v4-fashn-weights")
SHAPES = ((864, 576), (576, 384))
CANVAS_FILES = ("scene", "pose", "garment", "garment_pose", "padding_ltrb")
FILES = ("wider-source.png", "garment.png", "u1pro-aligned.png", "u1pro-raw.png", "edit-receipt.json", "result.json")


class EndpointConditions:
    def __init__(self):
        from engine.fashn_mlx import local_pose_detector
        from training.fashn_v15 import upstream
        from training.hybrid_teacher_v60 import HybridConditioner
        from training.real_sources_v31 import SemanticParser
        from training.teacher_factory import PoseReader

        cv2.setNumThreads(1)
        self.pose = PoseReader()
        self.parser = SemanticParser()
        _, pose_util, _ = upstream(UPSTREAM)
        self.prep = HybridConditioner(self.parser, local_pose_detector(pose_util, WEIGHTS), UPSTREAM)

    def generate(self, row, files, folder):
        from engine.livemirror_engine import sized_maps
        from training.experience_v70 import sleeve_type
        from training.teacher_v60 import print_mask

        source = read_image(files["wider-source.png"], "RGB")
        target = read_image(files["u1pro-aligned.png"], "RGB")
        if source.size != target.size:
            raise ValueError("Endpoint target and condition must share coordinates")
        person = np.asarray(source)
        points = self.pose(person)
        if points is None or points.shape != (33, 4) or not np.isfinite(points).all():
            raise ValueError("Endpoint needs valid MediaPipe 33-point pose")
        cloth = read_image(files["garment.png"], "RGBA")
        case = self.prep.prepare(person, points, row["garment_category"], preserve_hem=True,
                                 target_sleeve=sleeve_type(cloth, row["garment_category"]))
        x0, y0, x1, y1 = case["roi"]
        extent = case["virtual_extension"]
        orig = np.asarray(target)[y0:y1, x0:x1]
        old = case["old_maps"][y0:y1, x0:x1]
        parsed = sized_maps(self.parser(np.asarray(target)), target.size)[y0:y1, x0:x1]
        valid = ~case["exclusion"]
        fabric = (parsed[..., 4] >= .40) & valid
        erased = (old[..., 4] >= .32) & (parsed[..., 2] >= .42) & ~fabric & valid
        masks = np.stack((fabric, print_mask(orig, fabric), erased, valid)).transpose(1, 2, 0).astype(np.uint8)
        official_size = case["official_rgb"].shape[1::-1]
        target_rgb = cv2.resize(cv2.copyMakeBorder(orig, 0, extent, 0, 0, cv2.BORDER_REPLICATE),
                                official_size, interpolation=cv2.INTER_AREA)
        masks = cv2.resize(cv2.copyMakeBorder(masks, 0, extent, 0, 0, cv2.BORDER_CONSTANT, value=0),
                           official_size, interpolation=cv2.INTER_NEAREST_EXACT)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "landmarks.npy", points, allow_pickle=False)
        for key, shape in zip(("native", "fast"), SHAPES, strict=True):
            scene, pose, garment, garment_pose, padding = self.prep.canvas(case, cloth, shape)
            ltrb = np.asarray(padding.pad_fn.padding_mem)
            target_canvas = padding(target_rgb)
            mask_canvas = padding(masks, interpolation=cv2.INTER_NEAREST_EXACT)
            with (folder / f"{key}-endpoint.npz.tmp").open("wb") as fp:
                np.savez_compressed(fp, scene=scene, pose=pose, garment=garment, garment_pose=garment_pose,
                                    padding_ltrb=ltrb, target_rgb=target_canvas, masks=mask_canvas)
            (folder / f"{key}-endpoint.npz.tmp").replace(folder / f"{key}-endpoint.npz")
        write_json(folder / "conditions.json", {
            "case": row["name"], "sha256": {name: sha256(folder / name) for name in ("landmarks.npy", "native-endpoint.npz", "fast-endpoint.npz")},
            "target_sha256": sha256(files["u1pro-aligned.png"]), "roi_ltrb": list(case["roi"]),
            "virtual_extension_px": extent, "training_layout": "HWC",
            "mask_channels": ["fabric", "print", "old_sleeve_replaced_by_skin", "editable_real_roi"],
        })


def read_image(path, mode):
    with Image.open(path) as image:
        return image.convert(mode)


def checked_files(folder, mapping):
    result = {}
    for name, digest in mapping.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Source artifact changed: {path}")
        result[name] = path
    return result


def check_native(folder):
    with np.load(folder / "trajectory.npz", allow_pickle=False) as value:
        if (value["student_states"].shape != (4, *SHAPES[0], 3)
                or value["student_times"].shape != (4,) or value["student_times"][0] != 0
                or value["student_times"][-1] != 1 or not np.all(np.diff(value["student_times"]) > 0)
                or not np.isfinite(value["student_states"]).all() or value["scene"].shape != (*SHAPES[0], 3)):
            raise ValueError(f"Invalid native trajectory: {folder.name}")
    with np.load(folder / "fast-condition.npz", allow_pickle=False) as value:
        if set(CANVAS_FILES) - set(value.files) or value["scene"].shape != (*SHAPES[1], 3):
            raise ValueError(f"Invalid projected trajectory condition: {folder.name}")


def load_sample(root, row, shape):
    """Read a hydrated sample using the common condition and supervision contract."""
    if shape not in SHAPES:
        raise ValueError("Expected canvas height and width (864, 576) or (576, 384)")
    folder = root / row["member_prefix"]
    if row["supervision"] == "endpoint_rgb":
        filename = "native-endpoint.npz" if shape == SHAPES[0] else "fast-endpoint.npz"
        with np.load(folder / filename, allow_pickle=False) as value:
            fields = {name: value[name] for name in (*CANVAS_FILES, "target_rgb", "masks")}
        if (fields["target_rgb"].shape != (*shape, 3) or fields["target_rgb"].dtype != np.uint8
                or fields["masks"].shape != (*shape, 4)
                or not fields["masks"][..., 0].any() or not fields["masks"][..., 3].any()):
            raise ValueError(f"Invalid U1 Pro target/ROI: {row['name']}")
        return fields
    if row["supervision"] != "trajectory":
        raise ValueError(f"Unrecognized set of supervision targets: {row['supervision']}")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as value:
        fields = {key: value[key] for key in (*CANVAS_FILES, "student_states", "student_times", "masks")}
    if shape == SHAPES[1]:
        with np.load(folder / "fast-condition.npz", allow_pickle=False) as value:
            fields.update({key: value[key] for key in CANVAS_FILES})
    return fields


def native_entries():
    manifest = NATIVE_ARCHIVE / "accepted.jsonl"
    acceptance = read_json(NATIVE_ARCHIVE / "acceptance.json")
    if sha256(manifest) != acceptance["accepted_manifest_sha256"]:
        raise ValueError("The 48 approved native references changed")
    rows = read_lines(manifest)
    if len(rows) != 48:
        raise ValueError("The native archive must contribute 48 accepted trajectories")
    for row in rows:
        folder = Path(row["source_archive"]) / row["name"]
        files = checked_files(folder, row["artifacts"])
        check_native(folder)
        files["teacher.json"] = folder / "teacher.json"
        yield row, "trajectory", files


def seed_entries():
    rows = read_lines(SEED / "accepted.jsonl")
    if len(rows) != 13:
        raise ValueError("Expected exactly 13 signed seeds satisfying the final gate")
    for row in rows:
        source, output = Path(row["source_dir"]), Path(row["output_dir"])
        pinned_source = read_json(source / "teacher.json")["files"]
        assets = checked_files(source, {name: pinned_source[name] for name in FILES[:2]})
        assets |= checked_files(output, {FILES[2]: row["teacher_sha256"], FILES[3]: row["raw_sha256"]})
        for name in FILES[4:]:
            assets[name] = output / name
        yield row, "endpoint_rgb", assets


def batch_entries():
    rows = read_pinned_batch()
    if not all((BATCH / row["name"] / "result.json").is_file() for row in rows):
        raise ValueError("The V7.1 batch must be evaluated before packaging")
    for row in rows:
        folder = BATCH / row["name"]
        result = read_json(folder / "result.json")
        if result["name"] != row["name"]:
            raise ValueError(f"Mismatched receipt: {row['name']}")
        if not result["passed"]:
            continue
        if (not verdict_passed(result.get("judge")) or result["face_alpha_max"] != 0.
                or result["mean_keypoint_error_px"] > 4. or result["max_keypoint_error_px"] > 6.5
                or result["rejections"]):
            raise ValueError(f"Rejected pair marked as passed: {row['name']}")
        receipt = read_json(folder / "edit-receipt.json")
        if receipt["editor"] != EDITOR or receipt["input_files"] != row["input_files"]:
            raise ValueError(f"U1 Pro provenance mismatch: {row['name']}")
        assets = checked_files(folder, row["input_files"] | {
            "u1pro-aligned.png": result["aligned_sha256"], "u1pro-raw.png": receipt["raw_sha256"],
        })
        assets |= {name: folder / name for name in FILES[4:]}
        yield {**row, "teacher_sha256": result["aligned_sha256"], "gate": result}, "endpoint_rgb", assets


def add_conditions(entries):
    prep = None
    for row, supervision, assets in entries:
        if supervision == "endpoint_rgb":
            folder = WORK / row["name"]
            receipt = folder / "conditions.json"
            mapping = None
            if receipt.is_file():
                prior = read_json(receipt)
                required = {"landmarks.npy", "native-endpoint.npz", "fast-endpoint.npz"}
                if set(prior["sha256"]) == required and prior["target_sha256"] == sha256(assets["u1pro-aligned.png"]):
                    mapping = prior["sha256"]
            if mapping is None:
                if prep is None:
                    prep = EndpointConditions()
                prep.generate(row, assets, folder)
                mapping = read_json(receipt)["sha256"]
            assets = assets | checked_files(folder, mapping) | {"conditions.json": receipt}
        yield row, supervision, assets


@contextmanager
def compressed_archive(path):
    with path.open("wb") as destination:
        process = subprocess.Popen(["zstd", "-T2", "-3", "-q", "-c"], stdin=subprocess.PIPE, stdout=destination)
        try:
            with tarfile.open(fileobj=process.stdin, mode="w|") as archive:
                yield archive
        finally:
            process.stdin.close()
            if process.wait():
                raise RuntimeError(f"zstd failure for {path.name}")


def package_rows(entries, name):
    output = OUTPUT / "shards"
    output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(entries), 12):
        subset = entries[start:start+12]
        filename = f"{name}-{start+1:03d}-{start+len(subset):03d}.tar.zst"
        final = output / filename
        temporary = final.with_suffix(".tmp")
        rows = []
        for row, supervision, assets in subset:
            entries_sha = {n: sha256(p) for n, p in assets.items()}
            rows.append({**row, "supervision": supervision, "shard": f"shards/{filename}",
                         "member_prefix": f"pairs/{row['name']}", "packaged_files": entries_sha})
        # Match the exact files, so a resumed pack neither silently reuses stale
        # supervised targets nor re-compresses large, already verified shards.
        receipt = final.with_suffix(".json")
        checksum = {path: sha for row in rows for path, sha in
                    ((f"{row['member_prefix']}/{name}", sha) for name, sha in row["packaged_files"].items())}
        if not receipt.is_file() or not final.is_file() or read_json(receipt) != {
            "sha256": sha256(final), "files": checksum,
        }:
            with compressed_archive(temporary) as stream:
                for row, _, assets in subset:
                    for member, file in sorted(assets.items()):
                        info = tarfile.TarInfo(f"pairs/{row['name']}/{member}")
                        info.size = file.stat().st_size
                        with file.open("rb") as fp:
                            stream.addfile(info, fp)
            temporary.replace(final)
            verify_tar(final, checksum)
            write_json(receipt, {"sha256": sha256(final), "files": checksum})
        yield from rows


def verify_tar(path, expected):
    import hashlib

    process = subprocess.Popen(["zstd", "-q", "-dc", str(path)], stdout=subprocess.PIPE)
    found = set()
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            for member in archive:
                if not member.isfile() or member.name in found or member.name not in expected:
                    raise ValueError(f"Unexpected training asset: {member.name}")
                with archive.extractfile(member) as fp:
                    value = hashlib.sha256()
                    while block := fp.read(1024 * 1024):
                        value.update(block)
                if value.hexdigest() != expected[member.name]:
                    raise ValueError(f"Training archive hash mismatch: {member.name}")
                found.add(member.name)
    finally:
        process.stdout.close()
        if process.wait():
            raise ValueError(f"Cannot read compressed training shard: {path}")
    if found != set(expected):
        raise ValueError(f"Missing training members: {path}")


def archive_batch_qc():
    rows = read_pinned_batch()
    files = {}
    for row in rows:
        folder = BATCH / row["name"]
        for name in (*FILES, "flash-initial-result.json", "flash-repair.json"):
            path = folder / name
            if path.is_file():
                key = f"{row['name']}/{name}"
                files[key] = path
    final = BATCH / "qc-artifacts.tar.zst"
    temp = final.with_suffix(".tmp")
    mapping = {name: sha256(path) for name, path in files.items()}
    with compressed_archive(temp) as archive:
        for name, path in files.items():
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            with path.open("rb") as fp:
                archive.addfile(info, fp)
    verify_tar(temp, mapping)
    temp.replace(final)
    write_json(BATCH / "qc-artifacts-manifest.json", {"sha256": sha256(final), "files": mapping})
    return final


def assemble(*, partial=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    native = list(native_entries())
    seeds = list(seed_entries())
    extra = [] if partial else list(batch_entries())
    isolation = isolation_check([r for r, _, _ in native + seeds + extra])
    native_rows = list(package_rows(native, "fashn"))
    seed_rows = list(package_rows(list(add_conditions(seeds)), "u1pro-seeds"))
    if partial:
        print(f"Prepared and verified {len(native_rows)} trajectory and {len(seed_rows)} seed rows.", flush=True)
        return
    batch_rows = list(package_rows(list(add_conditions(extra)), "u1pro-batch"))
    qc = archive_batch_qc()
    rows = native_rows + seed_rows + batch_rows
    write_jsonl(OUTPUT / "training-manifest.jsonl", rows)
    checked = {p.relative_to(OUTPUT).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size}
               for p in [OUTPUT / "training-manifest.jsonl", *sorted((OUTPUT / "shards").glob("*.tar.zst"))]}
    summary = {
        "status": "awaiting_visual_signoff",
        "total": len(rows), "target": 110, "target_reached": len(rows) >= 110,
        "by_supervision": dict(Counter(r["supervision"] for r in rows)),
        "by_category": dict(Counter(r["garment_category"] for r in rows)),
        "accepted_u1pro_seeds": len(seed_rows), "accepted_u1pro_batch": len(batch_rows),
        "endpoint_by_focus": dict(Counter(r["focus"] for r in seed_rows + batch_rows)),
        "batch_by_focus": dict(Counter(r["focus"] for r in batch_rows)),
        "isolation": isolation, "training_started": False, "editor": EDITOR, "judge": JUDGE,
        "scales_hw": [list(shape) for shape in SHAPES], "student_steps": 3,
        "base_fashn_sha256": BASE_SHA256,
        "fast_adapter": {
            "path": "artifacts_archive/v60/checkpoints/fashn_v15_fast_lora_m5_576x384.safetensors",
            "rope_scale": 1.5,
        },
        "provenance_archive": {"sha256": sha256(qc), "path": str(qc)}, "files": checked,
    }
    write_json(OUTPUT / "MANIFEST.json", summary)
    print(f"Verified {len(rows)} training examples ({len(native_rows)} trajectory, "
          f"{len(seed_rows)} signed seeds, {len(batch_rows)} new endpoints).", flush=True)


def verify(root):
    summary = read_json(root / "MANIFEST.json")
    files = summary["files"]
    for relative, expected in files.items():
        path = root / relative
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Package hash mismatch: {relative}")
    rows = read_lines(root / "training-manifest.jsonl")
    if len(rows) != summary["total"]:
        raise ValueError("Manifest count mismatch")
    grouped = {}
    for row in rows:
        members = grouped.setdefault(row["shard"], {})
        for name, digest in row["packaged_files"].items():
            key = f"{row['member_prefix']}/{name}"
            if key in members:
                raise ValueError(f"Duplicate archive member: {key}")
            members[key] = digest
    for shard, expected in grouped.items():
        verify_tar(root / shard, expected)
    print(f"Verified every member of {len(grouped)} training shards, {len(rows)} pairs.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "publish", "verify"))
    cli.add_argument("--root", type=Path, default=OUTPUT, help="Mac Studio training package to verify")
    args = cli.parse_args()
    if args.phase == "verify":
        verify(args.root)
    else:
        assemble(partial=args.phase == "prepare")


if __name__ == "__main__":
    main()
