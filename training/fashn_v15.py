"""Pinned FASHN v1.5 pixel-flow runtime with deterministic cached conditioning."""
from collections import OrderedDict
from concurrent.futures import CancelledError
from functools import lru_cache, partial
from hashlib import sha256
from importlib import import_module, machinery, util
import math
from pathlib import Path
import sys
from time import sleep
from types import ModuleType

import cv2
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from torch.utils.checkpoint import checkpoint

from training.hardware import cuda_amp_dtype

BASE_SHA256 = "d6cd38286885bc29fa487ea9383f80ffeb95862e7747c630d42c5d3c05bdd35a"
NOISE_VERSION = "torch_cpu_float32_nchw_per_sample_v1"
NATIVE = (864, 576)
FAST = (576, 384)
WEBCAM_NATIVE = (432, 768)
GARMENT_SHAPE = (576, 384)
GARMENT_CACHE_SIZE = 8


def check_keyframe_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise CancelledError("The originating keyframe request ended")


def mps_attention_with_yield(queries, keys, values):
    attention = torch.nn.functional.scaled_dot_product_attention
    query_chunk = 1152
    if queries.device.type != "mps" or queries.size(-2) <= query_chunk:
        return attention(queries, keys, values)
    output = []
    for chunk in queries.split(query_chunk, dim=-2):
        # Bound each GPU dispatch while keeping the full key and value tensors.
        output.append(attention(chunk.contiguous(), keys, values))
        torch.mps.synchronize()
        sleep(.0015)
    return torch.cat(output, dim=-2)


def mps_projection_with_yield(layer, source):
    linear = torch.nn.functional.linear
    tokens = 768
    if (source.device.type != "mps" or source.ndim != 3 or source.shape[1] <= tokens
            or source.shape[1] * layer.weight.numel() < 4_000_000_000):
        return linear(source, layer.weight, layer.bias)
    output = []
    for chunk in source.split(tokens, dim=1):
        output.append(linear(chunk.contiguous(), layer.weight, layer.bias))
        torch.mps.synchronize()
        sleep(.001)
    return torch.cat(output, dim=1)


def enable_mps_projection_yield(layer):
    if isinstance(layer, torch.nn.Linear):
        layer.forward = partial(mps_projection_with_yield, layer)


@lru_cache(maxsize=4)
def upstream(source=None, *, cooperative=False):
    """Import the pinned base model without initializing its optional human parser."""
    if source is None:
        spec = util.find_spec("fashn_vton")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("Provide the pinned FASHN source or install its package")
        code = Path(next(iter(spec.submodule_search_locations))).resolve()
    else:
        code = Path(source).resolve()
    if not (code / "tryon_mmdit.py").is_file():
        raise FileNotFoundError(code)
    namespace = "_pfwarp_live_fashn_v15" if cooperative else "_pfwarp_pinned_fashn_v15"
    package = ModuleType(namespace)
    package.__path__ = [str(code)]
    package.__spec__ = machinery.ModuleSpec(namespace, loader=None, is_package=True)
    sys.modules.setdefault(namespace, package)
    core = import_module(f"{namespace}.tryon_mmdit")
    if cooperative:
        core._attn_processor = mps_attention_with_yield
    pose = import_module(f"{namespace}.dwpose")
    utils = import_module(f"{namespace}.utils")
    return core, pose, utils


def pack_noise(seeds, shape, device, dtype):
    items = [torch.randn((3, *shape), generator=torch.Generator(device="cpu").manual_seed(int(seed)),
                         dtype=torch.float32) for seed in seeds]
    return torch.stack(items).to(device=device, dtype=dtype)


def fit_canvas(rgb, shape, *, border=cv2.BORDER_REPLICATE, top_anchored=False, value=0, interpolation=None):
    h, w = rgb.shape[:2]
    out_h, out_w = shape
    scale = min(out_w / w, out_h / h)
    cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
    left = (out_w - cw) // 2
    top = min(24, out_h - ch) if top_anchored else (out_h - ch) // 2
    if interpolation is None:
        interpolation = cv2.INTER_AREA if scale <= 1 else cv2.INTER_CUBIC
    image = cv2.resize(rgb, (cw, ch), interpolation=interpolation)
    output = cv2.copyMakeBorder(image, top, out_h - ch - top, left, out_w - cw - left, border, value=value)
    return output, (left, top, cw, ch)


def garment_patch_indices(foreground, patch_size, dilation):
    if dilation < 1 or dilation % 2 != 1:
        raise ValueError("Garment patch dilation must be a positive odd integer")
    mask = torch.from_numpy(np.ascontiguousarray(foreground, dtype=np.float32))[None, None]
    pooled = torch.nn.functional.max_pool2d(mask, patch_size, stride=patch_size)
    halo = torch.nn.functional.max_pool2d(pooled, dilation, stride=1, padding=dilation // 2)
    active = torch.nonzero(halo.flatten(), as_tuple=True)[0]
    if active.numel() == 0:
        raise ValueError("No foreground garment patches on the canvas")
    return active


def garment_identity(garment):
    rgba = garment.convert("RGBA")
    digest = sha256(f"{rgba.width}x{rgba.height}:".encode())
    digest.update(rgba.tobytes())
    return digest.hexdigest()


def native_rope_grid(ids, shape, patch_size, rope_scale):
    if rope_scale == 1.:
        return ids
    if rope_scale != 1.5 or tuple(shape) != FAST:
        raise ValueError("Native RoPE interpolation at 1.5 is defined on the 576x384 fast canvas")
    rows = torch.linspace(0, NATIVE[0] // patch_size - 1, shape[0] // patch_size, device=ids.device)
    cols = torch.linspace(0, NATIVE[1] // patch_size - 1, shape[1] // patch_size, device=ids.device)
    projected = ids.clone()
    projected[..., 1] = rows[ids[..., 1].long()]
    projected[..., 2] = cols[ids[..., 2].long()]
    return projected


class FashnV15:
    def __init__(self, weights, garment, device, shape=NATIVE, source=None, core=None, detector=None, cooperative=False,
                 *, dtype=None, load_pose_detector=True, garment_shape=None, prune_garment_bg=False, garment_dilation=3,
                 rope_scale=1., pad_mode="legacy", agnostic_mode=None):
        self.device = torch.device(device)
        if pad_mode not in ("legacy", "zero", "white_replicate"):
            raise ValueError(f"Unknown FASHN padding mode: {pad_mode}")
        self.pad_mode = pad_mode
        if agnostic_mode not in (None, "v53") or (agnostic_mode and pad_mode == "legacy"):
            raise ValueError("Agnostic generation requires an explicit conditioning padding profile")
        self.agnostic_mode = agnostic_mode
        self.agnostic_parser = self.agnostic_poses = None
        self.cooperative = cooperative and self.device.type == "mps"
        self.modules, pose, self.utils = upstream(source, cooperative=self.cooperative)
        self.dtype = (dtype if dtype is not None else
                      cuda_amp_dtype(self.device) if self.device.type == "cuda" else torch.float16)
        self.shape = tuple(shape)
        self.garment_shape = tuple(garment_shape) if garment_shape is not None else self.shape
        if any(n <= 0 or n % 12 for n in (*self.shape, *self.garment_shape)):
            raise ValueError("FASHN image dimensions must be divisible by patch size 12")
        if core is None:
            core = self.modules.TryOnModel(input_shape=self.shape)
            state = load_file(Path(weights) / "model.safetensors")
            core.load_state_dict(state, strict=True, assign=True)
            del state
        self.core = core.eval().requires_grad_(False).to(device=self.device, dtype=self.dtype)
        if self.cooperative:
            self.core.apply(enable_mps_projection_yield)
        self.detector = detector
        if self.detector is None and load_pose_detector:
            self.detector = pose.DWposeDetector(checkpoints_dir=str(Path(weights) / "dwpose"),
                                               device=f"cuda:{self.device.index or 0}" if self.device.type == "cuda" else "cpu")
        self.draw_pose = pose.draw_pose
        self.checkpoint_blocks = False
        self._garment_cache = OrderedDict()
        self._garment_border = cv2.BORDER_CONSTANT if pad_mode != "legacy" else (
            cv2.BORDER_REFLECT_101 if garment_shape is None and not prune_garment_bg else cv2.BORDER_CONSTANT)
        self._garment_border_value = 0 if pad_mode == "zero" else (255, 255, 255)
        self._garment_prune, self._garment_dilation = prune_garment_bg, garment_dilation
        self._garment_rope_scale = rope_scale
        self._null_tokens = None
        with torch.no_grad():
            patch = self.core.patch_size
            _, x_ids = self.modules.prepare(torch.empty(1, 1, self.shape[0] // patch, self.shape[1] // patch))
            x_ids = native_rope_grid(x_ids, self.shape, patch, rope_scale)
            # The upstream rotary math uses float64, which Apple MPS lacks.
            # Positions are fixed for a canvas, so compute once on CPU.
            self.x_position = self.core.pe_embedder(x_ids).to(self.device)
            self.position = self.x_position
        self.set_garment(garment)

    @torch.inference_mode(False)
    @torch.no_grad()
    def set_garment(self, garment):
        """Select a garment on this runtime and return whether its conditioning was cached."""
        key = garment_identity(garment)
        cached = self._garment_cache.get(key)
        hit = cached is not None
        if hit:
            self._garment_cache.move_to_end(key)
        else:
            alpha = garment.getchannel("A") if "A" in garment.getbands() else None
            rgb = garment.convert("RGB")
            if alpha is not None:
                rgb = Image.composite(rgb, Image.new("RGB", garment.size, "white"), alpha)
            framed, _ = fit_canvas(np.asarray(rgb), self.garment_shape, border=self._garment_border,
                                   value=self._garment_border_value)
            pose = np.zeros((*self.garment_shape, 1), dtype=np.uint8)
            joined = self.tensor([np.concatenate((framed, pose), axis=2)])
            tokens, ids = self.modules.prepare(self.core.garment_embedder(joined))
            if self._null_tokens is None:
                self._null_tokens, _ = self.modules.prepare(self.core.garment_embedder(torch.zeros_like(joined)))
            null_tokens = self._null_tokens
            count = int(ids.shape[1])
            active = None
            if self._garment_prune:
                foreground = np.any(framed < 250, axis=-1)
                if alpha is not None:
                    alpha_canvas, _ = fit_canvas(np.asarray(alpha), self.garment_shape, border=cv2.BORDER_CONSTANT)
                    foreground |= alpha_canvas > 0
                active = garment_patch_indices(foreground, self.core.patch_size, self._garment_dilation)
                indices = active.to(self.device)
                tokens = tokens.index_select(1, indices)
                null_tokens = null_tokens.index_select(1, indices)
                ids = ids.index_select(1, indices)
            ids = native_rope_grid(ids.cpu(), self.garment_shape, self.core.patch_size, self._garment_rope_scale)
            position = self.core.pe_embedder(ids).to(self.device)
            cached = (tokens, null_tokens, count, active, position, torch.cat((position, self.x_position), dim=2))
            self._garment_cache[key] = cached
            if len(self._garment_cache) > GARMENT_CACHE_SIZE:
                self._garment_cache.popitem(last=False)
        (self.garment_tokens, self.null_garment_tokens, self.garment_token_count, self.active_garment_indices,
         self.g_position, self.both_positions) = cached
        self.garment_sha256 = key
        return hit

    def tensor(self, images):
        pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        return pixels.to(device=self.device, dtype=torch.float32).div_(127.5).sub_(1).to(self.dtype)

    def zero_padded_condition(self, image, keypoints, *, top_anchored=False):
        border = cv2.BORDER_REPLICATE if getattr(self, "pad_mode", "zero") == "white_replicate" else cv2.BORDER_CONSTANT
        canvas, box = fit_canvas(image, self.shape, border=border, top_anchored=top_anchored)
        drawing = self.draw_pose(keypoints, *image.shape[:2], grayscale=True)
        pose, _ = fit_canvas(drawing, self.shape, border=cv2.BORDER_CONSTANT, top_anchored=top_anchored,
                             interpolation=cv2.INTER_NEAREST_EXACT)
        return canvas, pose[..., None], box

    def condition_pixels(self, images, *, top_anchored=None, align_pose=None):
        if self.detector is None:
            raise RuntimeError("Precomputed FASHN poses are required when the pose detector is disabled")
        scene, pose, padding = [], [], []
        alignment = (False,) * len(images) if top_anchored is None else top_anchored
        pose_alignment = (False,) * len(images) if align_pose is None else align_pose
        for image, anchor, shift_pose in zip(images, alignment, pose_alignment, strict=True):
            if self.pad_mode != "legacy":
                keypoints = self.detector(image[..., ::-1].copy())
                canvas, hint, box = self.zero_padded_condition(image, keypoints, top_anchored=anchor)
                scene.append(canvas)
                pose.append(hint)
                padding.append(box)
                continue
            canvas, box = fit_canvas(image, self.shape, top_anchored=anchor)
            # The detector retains its centered portrait context. Translate the
            # hint to the very same pixel position as the top-anchored RGB.
            pose_canvas, pose_box = fit_canvas(image, self.shape) if anchor and shift_pose else (canvas, box)
            results = self.detector(pose_canvas[..., ::-1].copy())
            hint = self.draw_pose(results, *self.shape, grayscale=True)
            shift = box[1] - pose_box[1]
            if shift:
                hint = cv2.warpAffine(hint, np.float32([[1, 0, 0], [0, 1, shift]]),
                                      tuple(reversed(self.shape)), flags=cv2.INTER_NEAREST)
            scene.append(canvas)
            pose.append(hint[..., None])
            padding.append(box)
        return np.stack(scene), np.stack(pose), padding

    def condition(self, images):
        scene, pose, padding = self.condition_pixels(images)
        return self.tensor(scene), self.tensor(pose), padding

    def yield_mps(self, block_index, cancelled=None):
        check_keyframe_cancelled(cancelled)
        # Let Chrome schedule work between short groups of background MPS kernels.
        if self.cooperative and (block_index + 1) % 3 == 0:
            torch.mps.synchronize()
            sleep(.003)

    def velocity(self, x, t, person, pose, *, cfg=False, cancelled=None):
        """Conditional-only MMDiT. The Teacher also evaluates the null branch in one batch."""
        n = len(x)
        canvas_condition = torch.cat((person, pose), 1)
        garments = self.garment_tokens.expand(n, -1, -1)
        labels = torch.ones(n, device=x.device, dtype=torch.long)
        if cfg:
            canvas_condition = torch.cat((canvas_condition, torch.zeros_like(canvas_condition)))
            garments = torch.cat((garments, self.null_garment_tokens.expand(n, -1, -1)))
            labels = torch.cat((labels, torch.zeros_like(labels)))
            x, t = torch.cat((x, x)), torch.cat((t, t))
        core = self.core
        embedded = core.x_embedder(torch.cat((x, canvas_condition), 1))
        img = embedded.flatten(2).transpose(1, 2)
        conditioning = core.t_embedder(t) + core.y_embedder(labels)
        use_checkpoint = self.checkpoint_blocks and torch.is_grad_enabled()
        if core.use_patch_mixer:
            pos = self.position
            for index, block in enumerate(core.x_patch_mixer):
                img = checkpoint(block, img, conditioning, pos, use_reentrant=False) if use_checkpoint else block(img, conditioning, pos)
                self.yield_mps(index, cancelled)
        pe = self.both_positions
        for index, block in enumerate(core.double_blocks):
            if use_checkpoint:
                img, garments = checkpoint(block, img, garments, conditioning, pe, use_reentrant=False)
            else:
                img, garments = block(img, garments, conditioning, pe)
            self.yield_mps(index, cancelled)
        combined = torch.cat((garments, img), 1)
        for index, block in enumerate(core.single_blocks):
            combined = checkpoint(block, combined, conditioning, pe, use_reentrant=False) if use_checkpoint else block(combined, conditioning, pe)
            self.yield_mps(index, cancelled)
        value = core.final_layer(combined[:, garments.shape[1]:], conditioning)
        h, w = (size // core.patch_size for size in self.shape)
        value = value.transpose(1, 2).reshape(len(x), -1, h, w)
        result = self.utils.unpack_images(value, core.patch_size)
        return result.chunk(2, dim=0) if cfg else result

    def euler(self, noise, person, pose, steps, guidance=1., *, cancelled=None):
        schedule = self.utils.get_rf_schedule(num_steps=steps, mu=1.5)
        value = noise
        for idx, (now, after) in enumerate(zip(schedule[:-1], schedule[1:], strict=True)):
            check_keyframe_cancelled(cancelled)
            time = torch.full((len(value),), now, device=self.device, dtype=self.dtype)
            if guidance != 1. and idx < len(schedule) - 2:
                cond, unconditional = self.velocity(value, time, person, pose, cfg=True, cancelled=cancelled)
                speed = unconditional + guidance * (cond - unconditional)
            else:
                speed = self.velocity(value, time, person, pose, cancelled=cancelled)
            value = value + (after - now) * speed
        return value

    @torch.inference_mode()
    def generate(self, images, seeds, steps, guidance=1., *, top_anchored=None, align_pose=None, cancelled=None):
        check_keyframe_cancelled(cancelled)
        pixels, positions, padding = self.condition_pixels(images, top_anchored=top_anchored, align_pose=align_pose)
        result = self.euler(pack_noise(seeds, self.shape, self.device, self.dtype),
                            self.tensor(pixels), self.tensor(positions), steps, guidance, cancelled=cancelled)
        return self.images(result, padding, [image.shape[:2] for image in images]), positions

    @torch.inference_mode()
    def generate_agnostic(self, image, seed, steps, *, cancelled=None):
        if self.agnostic_mode != "v53" or self.detector is None:
            raise RuntimeError("Enable V5.3 agnostic mode and the unmasked DWPose detector")
        from training.agnostic_v53 import apache2_clothing_agnostic_v53
        from training.real_sources_v31 import SemanticParser
        from training.teacher_factory import PoseReader
        from training.teacher_v30 import restore_pose

        check_keyframe_cancelled(cancelled)
        if self.agnostic_parser is None:
            self.agnostic_parser = SemanticParser()
            self.agnostic_poses = PoseReader()
        parsed = self.agnostic_parser(image)
        pose = self.detector(image[..., ::-1].copy())
        landmarks = restore_pose(image, self.agnostic_poses)
        source = Path(self.modules.__file__).parent
        gray, erased, _, exclusion = apache2_clothing_agnostic_v53(image, parsed, pose, landmarks, source=source)
        canvas, hint, box = self.zero_padded_condition(gray, pose)
        noise = pack_noise([seed], self.shape, self.device, self.dtype)
        values = self.euler(noise, self.tensor([canvas]), self.tensor([hint]), steps, guidance=1., cancelled=cancelled)
        return np.asarray(self.images(values, [box], [image.shape[:2]])[0]), erased, exclusion

    @staticmethod
    def images(value, padding, sizes):
        result = (value.float().clamp(-1, 1).add(1).mul(127.5)).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        out = []
        for pixels, (x, y, w, h), (oh, ow) in zip(result, padding, sizes, strict=True):
            cut = pixels[y:y + h, x:x + w]
            out.append(Image.fromarray(cut if (h, w) == (oh, ow) else cv2.resize(cut, (ow, oh), interpolation=cv2.INTER_CUBIC)))
        return out
