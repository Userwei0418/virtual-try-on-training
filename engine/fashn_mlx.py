"""Pinned FASHN v1.5 keyframe inference on the Apple GPU."""
import math
from collections import OrderedDict
from pathlib import Path
from time import sleep

import cv2
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
import torch

from training.fashn_v15 import (BASE_SHA256, FAST, NATIVE, GARMENT_CACHE_SIZE, FashnV15, check_keyframe_cancelled,
                              fit_canvas, garment_identity, native_rope_grid, pack_noise, upstream)

HIDDEN = 1280
HEADS = 10
HEAD_DIM = 128
EPS = 1e-6
PATCH = 12


DETECTOR_COMPUTE = ("cpu2", "cpu4", "ane", "gpu")


def local_pose_detector(pose, weights, *, direct=False, provider="CPUExecutionProvider",
                        detector_compute="cpu2", detector_profile=None):
    """Use the pinned DWPose postprocessing with bounded CPU thread pools."""
    from importlib import import_module
    import onnxruntime as ort

    wholebody_class = import_module(pose.DWposeDetector.__module__).Wholebody
    detector = pose.DWposeDetector.__new__(pose.DWposeDetector)
    detector.pose_estimation = wholebody_class.__new__(wholebody_class)
    if detector_compute not in DETECTOR_COMPUTE:
        raise ValueError(f"Unsupported detector compute mode {detector_compute}")
    for attr, name in (("session_det", "yolox_l.onnx"), ("session_pose", "dw-ll_ucoco_384.onnx")):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4 if attr == "session_det" and detector_compute == "cpu4" else 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        if attr == "session_det":
            if detector_compute in ("ane", "gpu"):
                units = "CPUAndNeuralEngine" if detector_compute == "ane" else "CPUAndGPU"
                providers.insert(0, ("CoreMLExecutionProvider", {"MLComputeUnits": units,
                                         "RequireStaticInputShapes": "1", "ModelFormat": "MLProgram"}))
            if detector_profile:
                options.enable_profiling = True
                options.profile_file_prefix = str(detector_profile)
        elif provider == "CoreMLExecutionProvider":
            providers.insert(0, (provider, {"MLComputeUnits": "CPUAndNeuralEngine", "RequireStaticInputShapes": "1"}))
        session = ort.InferenceSession(str(Path(weights) / "dwpose" / name), sess_options=options, providers=providers)
        setattr(detector.pose_estimation, attr, session)
    if direct:
        from .pose_roi_v61 import ROIPose
        return ROIPose(detector)
    return detector


class MlxFashn:
    condition_pixels = FashnV15.condition_pixels
    zero_padded_condition = FashnV15.zero_padded_condition

    def __init__(self, weights, garment, source, *, lora=None, cooperative=False, load_pose_detector=True, shape=FAST,
                 dtype=mx.float16, hybrid_official=False, cache_limit_mib=None, base_weights=None, rope_scale=1.,
                 yield_blocks=4, layout=False, compile_ops=False, prune_garment=False, quantize=False,
                 direct_pose=False, pose_provider="CPUExecutionProvider", garment_cache_dir=None,
                 detector_compute="cpu2", yield_sleep_ms=None):
        if shape not in (FAST, NATIVE):
            raise ValueError(f"Unsupported FASHN canvas {shape}")
        self.shape = shape
        self.rope_scale = rope_scale
        self.dtype = dtype
        self.cooperative = cooperative
        self.yield_blocks = yield_blocks
        self.yield_sleep = yield_sleep_ms / 1000. if yield_sleep_ms is not None else (.001 if yield_blocks == 8 else .002)
        self.prune_garment = prune_garment
        self.garment_cache_dir = Path(garment_cache_dir) if garment_cache_dir else None
        if self.garment_cache_dir is not None:
            self.garment_cache_dir.mkdir(parents=True, exist_ok=True)
        self.pad_mode = "legacy"
        self.cache_limit = cache_limit_mib*(1 << 20) if cache_limit_mib else None
        if self.cache_limit:
            mx.set_cache_limit(self.cache_limit)
        self.frames_since_trim = 0
        self.height, self.width = (size // PATCH for size in shape)
        modules, pose, self.utils = upstream(source)
        self.detector = local_pose_detector(pose, weights, direct=direct_pose, provider=pose_provider,
                                            detector_compute=detector_compute) if load_pose_detector else None
        self.hybrid = None
        if hybrid_official:
            from training.hybrid_teacher_v60 import HybridConditioner

            self.hybrid = HybridConditioner(None, self.detector, source)
        self.draw_pose = pose.draw_pose
        _, position_ids = modules.prepare(torch.zeros(1, 1, self.height, self.width))
        position_ids = native_rope_grid(position_ids, self.shape, PATCH, rope_scale)
        embedding = modules.EmbedND(dim=128, theta=10000, axes_dim=(16, 56, 56))
        if base_weights is None:
            self.weights = {name: data.astype(self.dtype) for name, data in mx.load(str(weights / "model.safetensors")).items()}
        else:
            if any(data.dtype != dtype for data in base_weights.values()):
                raise ValueError("Shared FASHN weights must use the same dtype on both canvases")
            self.weights = dict(base_weights)
        self.settings = self.merge_lora(lora) if lora is not None else None
        self.transposed = set()
        self.quantized = {}
        if layout or quantize:
            self.optimize_weights(layout, quantize)
        self.compiled_blocks = {
            "x_patch_mixer": self.compile_blocks("x_patch_mixer", 4),
            "double_blocks": self.compile_blocks("double_blocks", 8),
            "single_blocks": self.compile_blocks("single_blocks", 16),
        } if compile_ops else None
        self.rope = mx.array(embedding(position_ids).numpy())
        self.full_positions = self.both_positions = mx.concatenate((self.rope, self.rope), axis=2)
        self.garments = OrderedDict()
        self.garment_positions = OrderedDict()
        self.set_garment(garment)
        self.null_garment = self.patch(mx.zeros((1, *shape, 4), dtype=self.dtype), "garment_embedder")
        self.time_frequency = mx.exp(-math.log(10000) * mx.arange(128, dtype=mx.float32) / 128)
        mx.eval(self.garment, self.null_garment, self.time_frequency, self.both_positions, *self.weights.values())

    def optimize_weights(self, layout, quantize):
        for name in tuple(self.weights):
            if not name.endswith(".weight"):
                continue
            weight = self.weights[name]
            if weight.ndim == 2 and name.removesuffix(".weight") + ".bias" in self.weights:
                if quantize and weight.shape[-1] % 64 == 0:
                    state = mx.quantize(weight, group_size=64, bits=8)
                    mx.eval(*state)
                    self.quantized[name] = state
                    del self.weights[name]
                elif layout:
                    self.weights[name] = mx.contiguous(weight.T)
                    mx.eval(self.weights[name])
                    self.transposed.add(name)
            elif layout and weight.ndim == 4 and name.endswith(".proj.weight"):
                self.weights[name] = mx.contiguous(weight.transpose(0, 2, 3, 1))
                mx.eval(self.weights[name])
                self.transposed.add(name)

    def merge_lora(self, path):
        from training.distill_fashn_lora import adapter_target

        updates, config = mx.load(str(path), return_metadata=True)
        if config.get("base_sha256") != BASE_SHA256 or config.get("guidance") != "1.0":
            raise ValueError("Fast-LoRA must match the pinned base and CFG-free runtime")
        rank = int(config["rank"])
        scale = float(config["alpha"]) / rank
        layers = [name.removesuffix(".weight") for name, weight in self.weights.items()
                  if name.endswith(".weight") and weight.ndim == 2 and adapter_target(name.removesuffix(".weight"))]
        if set(updates) != {f"{name}.{suffix}" for name in layers for suffix in ("up", "down")}:
            raise ValueError("Unexpected FASHN LoRA layers")
        for name in layers:
            key = name + ".weight"
            up, down = updates[name + ".up"], updates[name + ".down"]
            update = up.astype(mx.float32) @ down.astype(mx.float32)
            weight = (self.weights[key].astype(mx.float32) + scale * update).astype(self.dtype)
            mx.eval(weight)
            self.weights[key] = weight
        return config

    def garment_tokens(self, canvas):
        channels = mx.concatenate((self.pixels(canvas[None]), mx.full((1, *self.shape, 1), -1., dtype=self.dtype)), -1)
        return self.patch(channels, "garment_embedder")

    def set_garment(self, garment):
        key = garment_identity(garment)
        hit = key in self.garments
        self.garment_cache_source = "memory" if hit else "encoded"
        if not hit:
            positions = self.rope
            cache = None
            if self.garment_cache_dir and self.dtype == mx.float16 and self.hybrid and not self.prune_garment:
                cache = self.garment_cache_dir / f"hybrid1-{BASE_SHA256[:12]}-{self.shape[0]}-{self.shape[1]}-{key}.npy"
            cached = self.read_garment_cache(cache) if self.hybrid and not self.prune_garment else None
            if cached is not None:
                self.garments[key] = cached
                self.garment_cache_source = "disk"
            elif self.hybrid:
                cloth, pose = self.hybrid.garment_canvas(garment, self.shape)
                tokens = self.patch(self.pixels(np.concatenate((cloth, pose), -1)[None]), "garment_embedder")
                if self.prune_garment:
                    from training.fashn_v15 import garment_patch_indices
                    foreground = self.hybrid.garment_foreground(garment, self.shape)
                    if foreground.any():
                        indices = garment_patch_indices(foreground, PATCH, 5).numpy()
                        count = next(n for n in (512, 768, 1024, self.height*self.width) if n >= len(indices))
                        if count < self.height*self.width:
                            fill = np.setdiff1d(np.arange(self.height*self.width), indices, assume_unique=True)
                            ids = mx.array(np.sort(np.concatenate((indices, fill[:count-len(indices)]))).astype(np.int32))
                            tokens = mx.take(tokens, ids, axis=1)
                            positions = mx.take(positions, ids, axis=2)
                self.garments[key] = tokens
                if cache is not None and not self.prune_garment:
                    self.write_garment_cache(cache, tokens)
            else:
                rgba = garment.convert("RGBA")
                flat = Image.composite(rgba.convert("RGB"), Image.new("RGB", rgba.size, "white"), rgba.getchannel("A"))
                canvas, _ = fit_canvas(np.asarray(flat), self.shape, border=cv2.BORDER_REFLECT_101)
                self.garments[key] = self.garment_tokens(canvas)
            mx.eval(self.garments[key])
            self.garment_positions[key] = positions
            if self.cache_limit:
                mx.clear_cache()
        self.garments.move_to_end(key)
        self.garment_positions.move_to_end(key)
        if len(self.garments) > GARMENT_CACHE_SIZE:
            self.garments.popitem(last=False)
            self.garment_positions.popitem(last=False)
        self.garment_sha256, self.garment = key, self.garments[key]
        positions = self.garment_positions[key]
        self.both_positions = self.full_positions if positions is self.rope else mx.concatenate((positions, self.rope), axis=2)
        return self.garment_cache_source != "encoded"

    def read_garment_cache(self, path):
        if path is None or not path.is_file():
            return None
        try:
            values = np.load(path, allow_pickle=False)
            if values.dtype == np.float16 and values.shape == (1, self.height*self.width, HIDDEN) and np.isfinite(values).all():
                return mx.array(values, dtype=self.dtype)
        except (OSError, ValueError):
            pass
        return None

    def write_garment_cache(self, path, tokens):
        from tempfile import NamedTemporaryFile
        try:
            with NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as pending:
                pending_path = Path(pending.name)
                np.save(pending, np.array(tokens).astype(np.float16, copy=False), allow_pickle=False)
            pending_path.replace(path)
            entries = path.parent.glob(f"hybrid1-{BASE_SHA256[:12]}-*.npy")
            for old in sorted(entries, key=lambda f: f.stat().st_mtime, reverse=True)[32:]:
                old.unlink(missing_ok=True)
        except OSError:
            if 'pending_path' in locals():
                pending_path.unlink(missing_ok=True)

    def pixels(self, array):
        return (mx.array(array).astype(mx.float32) / 127.5 - 1).astype(self.dtype)

    def linear(self, src, name):
        key = name + ".weight"
        bias = self.weights[name + ".bias"]
        if key in self.quantized:
            return mx.quantized_matmul(src, *self.quantized[key], group_size=64, bits=8) + bias
        weight = self.weights[key]
        return mx.addmm(bias, src, weight if key in self.transposed else weight.T)

    def patch(self, src, name):
        stem = name + ".proj"
        key = stem + ".weight"
        weight = self.weights[key] if key in self.transposed else self.weights[key].transpose(0, 2, 3, 1)
        return (mx.conv2d(src, weight, stride=PATCH) + self.weights[stem + ".bias"]).reshape(
            src.shape[0], self.height * self.width, HIDDEN)

    def condition(self, t, labels):
        scaled = (mx.array([t], dtype=self.dtype) * 1000).astype(mx.float32)[:, None] * self.time_frequency
        times = mx.concatenate((mx.cos(scaled), mx.sin(scaled)), -1).astype(self.dtype)
        encoded = nn.silu(self.linear(times, "t_embedder.mlp.in_layer"))
        return self.linear(encoded, "t_embedder.mlp.out_layer") + self.weights["y_embedder.weight"][labels]

    def normed(self, src, scale, shift):
        return (1 + scale) * mx.fast.layer_norm(src, None, None, EPS) + shift

    def qkv(self, src, norm):
        b, count, _ = src.shape
        q, k, v = src.reshape(b, count, 3, HEADS, HEAD_DIM).transpose(2, 0, 3, 1, 4)
        q = mx.fast.rms_norm(q, None, EPS) * self.weights[norm + ".query_norm.scale"]
        k = mx.fast.rms_norm(k, None, EPS) * self.weights[norm + ".key_norm.scale"]
        return q, k, v

    @staticmethod
    def attn(q, k, v, rope):
        def rotate(src):
            pair = src.astype(mx.float32).reshape(*src.shape[:-1], HEAD_DIM // 2, 1, 2)
            out = rope[..., 0] * pair[..., 0] + rope[..., 1] * pair[..., 1]
            return out.reshape(*src.shape).astype(src.dtype)
        value = mx.fast.scaled_dot_product_attention(rotate(q), rotate(k), v, scale=HEAD_DIM ** -.5)
        return value.transpose(0, 2, 1, 3).reshape(q.shape[0], q.shape[2], HIDDEN)

    def single(self, src, context, rope, name, *, linear=None):
        linear = self.linear if linear is None else linear
        shift, scale, gate = mx.split(linear(context, name + ".modulation.lin")[:, None], 3, -1)
        entry = linear(self.normed(src, scale, shift), name + ".linear1")
        attn, mlp = mx.split(entry, [3 * HIDDEN], -1)
        attended = self.attn(*self.qkv(attn, name + ".norm"), rope)
        output = linear(mx.concatenate((attended, nn.gelu_approx(mlp)), -1), name + ".linear2")
        return src + gate * output

    def double(self, image, cloth, context, name, *, linear=None, positions=None):
        linear = self.linear if linear is None else linear
        tokens, packs = [], []
        for src, branch in ((cloth, "txt"), (image, "img")):
            prefix = name + "." + branch
            shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = mx.split(
                linear(context, prefix + "_mod.lin")[:, None], 6, -1)
            qkv = linear(self.normed(src, scale, shift), prefix + "_attn.qkv")
            tokens.append(self.qkv(qkv, prefix + "_attn.norm"))
            packs.append((prefix, src, gate, mlp_shift, mlp_scale, mlp_gate))
        q, k, v = [mx.concatenate(components, 2) for components in zip(*tokens, strict=True)]
        attended = self.attn(q, k, v, self.both_positions if positions is None else positions)
        outputs = []
        for attn, (prefix, src, gate, shift, scale, mlp_gate) in zip(
                mx.split(attended, [cloth.shape[1]], 1), packs, strict=True):
            revised = src + gate * linear(attn, prefix + "_attn.proj")
            mlp = linear(self.normed(revised, scale, shift), prefix + "_mlp.0")
            outputs.append(revised + mlp_gate * linear(nn.gelu_approx(mlp), prefix + "_mlp.2"))
        return outputs[1], outputs[0]

    def compile_blocks(self, prefix, count):
        def chunk(names):
            if prefix == "double_blocks":
                def compute(image, cloth, context, positions):
                    for name in names:
                        image, cloth = self.double(image, cloth, context, name, positions=positions)
                    return image, cloth
            else:
                def compute(image, context, positions):
                    for name in names:
                        image = self.single(image, context, positions, name)
                    return image
            return mx.compile(compute)

        compiled = []
        for start in range(0, count, self.yield_blocks):
            stop = min(start + self.yield_blocks, count)
            names = tuple(f"{prefix}.{n}" for n in range(start, stop))
            compiled.append((stop - 1, chunk(names)))
        return compiled

    def yield_gpu(self, index, cancelled, *arrays, end_of_stage=False):
        check_keyframe_cancelled(cancelled)
        if self.cooperative and (end_of_stage or (index + 1) % self.yield_blocks == 0):
            mx.eval(*arrays)
            sleep(self.yield_sleep)

    def velocity(self, x, t, person, pose, cloth, labels, cancelled):
        a = self.patch(mx.concatenate((x, person, pose), axis=-1), "x_embedder")
        conditioning = self.condition(t, labels)
        context = nn.silu(conditioning)
        if self.compiled_blocks is None:
            for index in range(4):
                a = self.single(a, context, self.rope, f"x_patch_mixer.{index}")
                self.yield_gpu(index, cancelled, a, end_of_stage=index == 3)
            for index in range(8):
                a, cloth = self.double(a, cloth, context, f"double_blocks.{index}")
                self.yield_gpu(index, cancelled, a, cloth, end_of_stage=index == 7)
            combined = mx.concatenate((cloth, a), 1)
            for index in range(16):
                combined = self.single(combined, context, self.both_positions, f"single_blocks.{index}")
                self.yield_gpu(index, cancelled, combined, end_of_stage=index == 15)
        else:
            for index, compute in self.compiled_blocks["x_patch_mixer"]:
                a = compute(a, context, self.rope)
                self.yield_gpu(index, cancelled, a, end_of_stage=index == 3)
            for index, compute in self.compiled_blocks["double_blocks"]:
                a, cloth = compute(a, cloth, context, self.both_positions)
                self.yield_gpu(index, cancelled, a, cloth, end_of_stage=index == 7)
            combined = mx.concatenate((cloth, a), 1)
            for index, compute in self.compiled_blocks["single_blocks"]:
                combined = compute(combined, context, self.both_positions)
                self.yield_gpu(index, cancelled, combined, end_of_stage=index == 15)
        before = combined[:, cloth.shape[1]:]
        shift, scale = mx.split(self.linear(context, "final_layer.adaLN_modulation.1")[:, None], 2, -1)
        value = self.linear(self.normed(before, scale, shift), "final_layer.linear")
        return value.reshape((x.shape[0], self.height, self.width, 3, PATCH, PATCH)).transpose(
            0, 1, 4, 2, 5, 3).reshape(x.shape)

    def euler(self, noise, person, pose, schedule, *, garment=None, label=1, guidance=1., cancelled=None, observe=None):
        value = noise
        tokens = self.garment if garment is None else garment
        if self.prune_garment and (guidance != 1. or garment is not None):
            raise ValueError("Pruned FASHN requires cached garment positions and CFG-free sampling")
        labels = mx.array([label], dtype=mx.int32)
        if guidance != 1.:
            cfg_person = mx.concatenate((person, mx.zeros_like(person)))
            cfg_pose = mx.concatenate((pose, mx.zeros_like(pose)))
            cfg_tokens = mx.concatenate((tokens, self.null_garment))
            cfg_labels = mx.array([label, 0], dtype=mx.int32)
        for index, (now, after) in enumerate(zip(schedule[:-1], schedule[1:], strict=True)):
            check_keyframe_cancelled(cancelled)
            if guidance != 1. and index < len(schedule) - 2:
                cond, uncond = mx.split(self.velocity(mx.concatenate((value, value)), now, cfg_person, cfg_pose,
                                                      cfg_tokens, cfg_labels, cancelled), 2)
                speed = uncond + guidance * (cond - uncond)
            else:
                speed = self.velocity(value, now, person, pose, tokens, labels, cancelled)
            if observe is not None:
                observe(index, now, value, speed)
            value = value + (after - now) * speed
            mx.eval(value)
        return value

    def warm(self, steps):
        gray = np.full((*self.shape, 3), 127, dtype=np.uint8)
        pose = np.zeros((*self.shape, 1), dtype=np.uint8)
        self.render_canvas(gray, pose, 0, steps)

    def render_canvas(self, person, pose, seed, steps, *, garment=None, label=1, guidance=1., cancelled=None):
        noise = pack_noise([seed], self.shape, "cpu", torch.float16).permute(0, 2, 3, 1).numpy()
        schedule = self.utils.get_rf_schedule(num_steps=steps, mu=1.5)
        try:
            rgb = self.euler(mx.array(noise), self.pixels(person[None]), self.pixels(pose[None]), schedule,
                             garment=garment, label=label, guidance=guidance, cancelled=cancelled)
            return torch.from_numpy(np.array(rgb)).permute(0, 3, 1, 2)
        finally:
            self.frames_since_trim += 1
            if self.cache_limit and (self.frames_since_trim >= 8 or mx.get_cache_memory() >= .75*self.cache_limit):
                mx.clear_cache()
                self.frames_since_trim = 0

    def generate_hybrid(self, case, seed, steps, *, cancelled=None):
        person, pose, padding = self.hybrid.scene_canvas(case, self.shape)
        left, top, right, bottom = case["roi"]
        value = self.render_canvas(person, pose, seed, steps, cancelled=cancelled)
        image = self.utils.tensor_to_pil(value[0].float().clamp(-1, 1), unnormalize=True)
        return np.asarray(padding.unpad(image).resize((right-left, bottom-top), Image.Resampling.BICUBIC))

    def memory_report(self):
        return {"active_bytes": mx.get_active_memory(), "cache_bytes": mx.get_cache_memory(),
                "cache_limit_bytes": self.cache_limit, "peak_bytes": mx.get_peak_memory()}

    def generate(self, images, seeds, steps, guidance=1., *, top_anchored=None, align_pose=None, cancelled=None):
        if len(images) != 1 or len(seeds) != 1:
            raise ValueError("Live MLX keyframes expect one image and one seed")
        check_keyframe_cancelled(cancelled)
        person, pose, padding = self.condition_pixels(images, top_anchored=top_anchored, align_pose=align_pose)
        value = self.render_canvas(person[0], pose[0], seeds[0], steps, guidance=guidance, cancelled=cancelled)
        return FashnV15.images(value, padding, [images[0].shape[:2]]), pose
