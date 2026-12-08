"""Local garment catalog and validated uploads for a V6 LiveMirror session."""

from collections import OrderedDict
from hashlib import sha256 as digest
from io import BytesIO
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock

from fastapi import HTTPException, Request
from PIL import Image, UnidentifiedImageError

from training.archive import sha256
from training.fashn_v15 import garment_identity
from training.garments_v60 import active_catalog, normalize


ID = re.compile(r"[a-f0-9]{64}")
MAX_UPLOAD_BYTES = 8 << 20
UPLOAD_CACHE_SIZE = 64


async def garment_bytes(request: Request):
    if request.headers.get("Content-Type", "").split(";")[0] not in ("image/png", "image/jpeg"):
        raise HTTPException(415, "Upload a PNG or JPEG")
    data = bytearray()
    async for part in request.stream():
        data.extend(part)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Garment file exceeds 8 MiB")
    return bytes(data)


def load_garment(data, *, prepared=False, matting=None):
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as image:
            if image.width * image.height > 24_000_000 or max(image.size) > 8192:
                raise ValueError("Garment image is too large")
            if prepared:
                if image.format != "PNG" or "A" not in image.getbands():
                    raise ValueError("Prepared garments require a PNG with alpha")
                garment = image.convert("RGBA")
            else:
                garment = normalize(image, matting, prefer_studio=matting is not None)
            return garment_identity(garment), garment
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise ValueError("Unable to read garment image") from error


class GarmentLibrary:
    def __init__(self, root, upload_root, matting=None):
        self.root = Path(root)
        self.upload_root = Path(upload_root)
        self.upload_root.mkdir(parents=True, exist_ok=True)
        self.matting = matting
        self.catalog = {}
        self.upload_cache = OrderedDict()
        self.upload_cache_lock = Lock()
        for row in active_catalog(self.root):
            if row.get("split") == "heldout":
                continue
            identifier = row["garment_id"]
            path = (self.root / row["path"]).resolve()
            if not ID.fullmatch(identifier) or not path.is_relative_to(self.root.resolve()):
                raise ValueError("Invalid garment catalog path")
            if sha256(path) != row["sha256"]:
                raise ValueError(f"Garment archive SHA-256 mismatch for {identifier}")
            self.catalog[identifier] = (row, path)

    def path(self, identifier):
        if not ID.fullmatch(identifier):
            raise KeyError(identifier)
        if identifier in self.catalog:
            return self.catalog[identifier][1]
        path = self.upload_root / f"{identifier}.png"
        if not path.is_file():
            raise KeyError(identifier)
        return path

    def list(self):
        return [{"garment_id": identifier, "category": row["category"]}
                for identifier, (row, _) in self.catalog.items()] + [
                    {"garment_id": file.stem, "category": "upload"} for file in sorted(self.upload_root.glob("*.png"))
                    if ID.fullmatch(file.stem) and file.stem not in self.catalog]

    def category(self, identifier):
        return self.catalog[identifier][0]["category"] if identifier in self.catalog else "tshirt"

    def upload(self, data, *, prepared=False, expected_id=None):
        key = (prepared, digest(data).digest())
        with self.upload_cache_lock:
            cached = self.upload_cache.get(key)
            if cached is not None:
                try:
                    self.path(cached)
                except KeyError:
                    del self.upload_cache[key]
                else:
                    if expected_id is not None and cached != expected_id:
                        raise ValueError("Garment payload does not match its identifier")
                    self.upload_cache.move_to_end(key)
                    return cached
        identifier, image = load_garment(data, prepared=prepared, matting=self.matting)
        if expected_id is not None and identifier != expected_id:
            raise ValueError("Garment payload does not match its identifier")
        try:
            self.path(identifier)
        except KeyError:
            target = self.upload_root / f"{identifier}.png"
            with NamedTemporaryFile(dir=self.upload_root, suffix=".tmp", delete=False) as temporary:
                staged = Path(temporary.name)
                try:
                    image.save(temporary, format="PNG")
                    temporary.close()
                    staged.replace(target)
                finally:
                    staged.unlink(missing_ok=True)
        with self.upload_cache_lock:
            self.upload_cache[key] = identifier
            self.upload_cache.move_to_end(key)
            if len(self.upload_cache) > UPLOAD_CACHE_SIZE:
                self.upload_cache.popitem(last=False)
        return identifier
