"""Publish only V3 artifacts and verify expanded source/label packs before use."""
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile

from training.archive import verify, write_json
from training.repo_sync import ArchivePublisher

EXPANDED = frozenset(("teacher_pairs", "rescued_flow_pairs", "held_out_flow_pairs",
                      "topup_pairs", "topup_sources", "open_images_train", "open_images_validation",
                      "labeled_real_v31", "flow_semantic_v31"))
PERSONAL = "evaluations/live_closeup_gate/user_webcam_fleece_test.png"


def pack(archive, name, members):
    destination = archive / "datasets" / f"{name}.tar.zst"
    existing = [str(Path("datasets") / member) for member in members if (archive / "datasets" / member).exists()]
    if not existing:
        raise ValueError(f"No materialized data to package for {name}")
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
        staging = Path(handle.name)
    try:
        if shutil.which("zstd"):
            subprocess.run(["tar", "--zstd", "--no-xattrs", "--no-acls", "-cf", str(staging.resolve()),
                            "-C", str(archive), *existing], check=True)
        else:
            import zstandard

            with staging.open("wb") as output, zstandard.ZstdCompressor(level=3).stream_writer(output) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|") as bundle:
                    for member in existing:
                        bundle.add(archive / member, arcname=member)
        staging.replace(destination)
    finally:
        staging.unlink(missing_ok=True)
    return destination


def restore(archive):
    manifest = archive / "MANIFEST.json"
    if manifest.is_file():
        verify(archive, manifest)
    warnings = ["--warning=no-unknown-keyword"] if sys.platform == "linux" else []
    for bundle in sorted((archive / "datasets").glob("*.tar.zst")):
        if shutil.which("zstd"):
            subprocess.run(["tar", "--zstd", *warnings, "-xf", str(bundle.resolve()),
                            "-C", str(archive)], check=True)
        else:
            import zstandard

            with bundle.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as compressed:
                with tarfile.open(fileobj=compressed, mode="r|") as unpacked:
                    unpacked.extractall(archive, filter="data")


class V30Publisher(ArchivePublisher):
    def __init__(self, archive, branch):
        self.archive = archive.resolve()
        self.repository = self.archive.parent.parent
        self.branch = branch
        current = self.git("branch", "--show-current", capture=True).stdout.strip()
        if branch != current or not branch.startswith(("runs/v30-", "runs/v31-")):
            raise ValueError(f"V3 must use a separate run branch: {current}")

    def publish(self, label):
        # inventory() skips V1/V2 expanded pairs. Supply equivalent exclusions for V3.
        manifest = inventory_v30(self.archive)
        write_json(self.archive / "MANIFEST.json", manifest)
        self.git("add", "--", str(self.archive))
        changed = self.git("diff", "--cached", "--quiet", check=False)
        if changed.returncode == 1:
            self.git("commit", "-m", label)
        elif changed.returncode:
            changed.check_returncode()
        self.git("push", "origin", f"HEAD:refs/heads/{self.branch}")


def inventory_v30(archive):
    from datetime import datetime, timezone
    from training.archive import SEED, sha256
    import json

    paths = sorted(archive.rglob("*"))
    files = {}
    for path in paths:
        if not path.is_file() or path.name in ("MANIFEST.json", ".DS_Store") or path.suffix == ".tmp":
            continue
        relative = path.relative_to(archive)
        if len(relative.parts) >= 2 and relative.parts[0] == "datasets" and relative.parts[1] in EXPANDED:
            continue
        if relative.as_posix() == PERSONAL:
            continue
        files[relative.as_posix()] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    environment = archive / "training_logs/environment.json"
    return {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
            "environment": json.loads(environment.read_text()) if environment.exists() else None, "files": files}
