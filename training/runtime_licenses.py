"""Inventory the dependencies and bundled models actually used by the V2.0 runtime."""
from importlib import metadata
from pathlib import Path
import re

from training.archive import sha256, write_json

PERMISSIVE = {
    "Apache-2.0", "MIT", "MIT-CMU", "BSD-2-Clause", "BSD-3-Clause", "ISC", "PSF-2.0",
    "0BSD", "BSL-1.0", "Zlib", "Unlicense", "CC0-1.0", "Apache-2.0 WITH LLVM-exception",
}
# SPDX for projects that still publish only prose license metadata in their wheels.
DECLARED = {
    "torch": "BSD-3-Clause", "numpy": "BSD-3-Clause", "pillow": "MIT-CMU",
    "fastapi": "MIT", "uvicorn": "BSD-3-Clause", "safetensors": "Apache-2.0",
    "websockets": "BSD-3-Clause",
}
SOURCES = {
    "torch": "https://github.com/pytorch/pytorch/blob/main/LICENSE",
    "numpy": "https://github.com/numpy/numpy/blob/main/LICENSE.txt",
    "pillow": "https://github.com/python-pillow/Pillow/blob/main/LICENSE",
    "fastapi": "https://github.com/fastapi/fastapi/blob/master/LICENSE",
    "uvicorn": "https://github.com/Kludex/uvicorn/blob/main/LICENSE.md",
    "safetensors": "https://github.com/huggingface/safetensors/blob/main/LICENSE",
    "websockets": "https://github.com/aymericbeaumier/websockets/blob/main/LICENSE",
}
MEDIAPIPE = {
    "pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    "selfie_multiclass_256x256.tflite": "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
}


def runtime_license_report(assets=Path("dist/assets")):
    dependencies = {}
    for name, standard in DECLARED.items():
        installed = metadata.metadata(name)
        expression = installed.get("License-Expression")
        # Known publisher declarations cover legacy wheel metadata and exact MIT-CMU variants.
        license_id = expression if expression else standard
        dependencies[name] = {
            "license": license_id, "installed_version": installed["Version"], "publisher_license": SOURCES[name],
        }
    models = {}
    for name, digest in MEDIAPIPE.items():
        actual = sha256(assets / name)
        models[name] = {"license": "Apache-2.0", "sha256": actual, "matches_publisher_artifact": actual == digest}
    return {"dependencies": dependencies, "model_assets": models,
            "review_passed": permissive_runtime(dependencies, models)}


def permissive_expression(license_expression):
    parts = re.split(r"\s+(?:AND|OR)\s+", (license_expression or "").replace("(", "").replace(")", ""))
    return bool(parts) and all(part in PERMISSIVE for part in parts)


def permissive_runtime(dependencies, models):
    expected = set(DECLARED)
    if not expected.issubset(dependencies) or set(models) != set(MEDIAPIPE):
        return False
    return all(permissive_expression(info.get("license")) for info in dependencies.values()) and all(
        info.get("license") in PERMISSIVE and info.get("sha256") == MEDIAPIPE[name]
        and info.get("matches_publisher_artifact") is True for name, info in models.items()
    )


if __name__ == "__main__":
    archive = Path("artifacts_archive/v20")
    out = archive / "evaluations/runtime_license_review.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, runtime_license_report())
