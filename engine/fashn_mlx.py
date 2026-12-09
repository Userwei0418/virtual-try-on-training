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


def local_pose_detector(pose, weights):
    """Use the pinned DWPose postprocessing with bounded CPU thread pools."""
    from importlib import import_module
    import onnxruntime as ort

    wholebody_class = import_module(pose.DWposeDetector.__module__).Wholebody
    detector = pose.DWposeDetector.__new__(pose.DWposeDetector)
    detector.pose_estimation = wholebody_class.__new__(wholebody_class)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    for attr, name in (("session_det", "yolox_l.onnx"), ("session_pose", "dw-ll_ucoco_384.onnx")):
        session = ort.InferenceSession(str(Path(weights) / "dwpose" / name), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        setattr(detector.pose_estimation, attr, session)
    return detector


class MlxFashn:
    condition_pixels = FashnV15.condition_pixels
    zero_padded_condition = FashnV15.zero_padded_condition

    def __init__(self, weights, garment, source, *, lora=None, cooperative=False, load_pose_detector=True, shape=FAST,
                 dtype=mx.float16, hybrid_official=False, cache_limit_mib=None, base_weights=None, rope_scale=1.):
        if shape not in (FAST, NATIVE):
            raise ValueError(f"Unsupported FASHN canvas {shape}")
        self.shape = shape
        self.rope_scale = rope_scale
        self.dtype = dtype
        self.cooperative = cooperative
        self.pad_mode = "legacy"
        self.cache_limit = cache_limit_mib*(1 << 20) if cache_limit_mib else None
        if self.cache_limit:
            mx.set_cache_limit(self.cache_limit)
        self.frames_since_trim = 0
        self.height, self.width = (size // PATCH for size in shape)
        modules, pose, self.utils = upstream(source)
        self.detector = local_pose_detector(pose, weights) if load_pose_detector else None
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
        self.rope = mx.array(embedding(position_ids).numpy())
        self.both_positions = mx.concatenate((self.rope, self.rope), axis=2)
        self.garments = OrderedDict()
        self.set_garment(garment)
        self.null_garment = self.patch(mx.zeros((1, *shape, 4), dtype=self.dtype), "garment_embedder")
        self.time_frequency = mx.exp(-math.log(10000) * mx.arange(128, dtype=mx.float32) / 128)
        mx.eval(self.garment, self.null_garment, self.time_frequency, self.both_positions, *self.weights.values())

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
        if not hit:
            if self.hybrid:
                cloth, pose = self.hybrid.garment_canvas(garment, self.shape)
                self.garments[key] = self.patch(self.pixels(np.concatenate((cloth, pose), -1)[None]),
                                                "garment_embedder")
            else:
                rgba = garment.convert("RGBA")
                flat = Image.composite(rgba.convert("RGB"), Image.new("RGB", rgba.size, "white"), rgba.getchannel("A"))
                canvas, _ = fit_canvas(np.asarray(flat), self.shape, border=cv2.BORDER_REFLECT_101)
                self.garments[key] = self.garment_tokens(canvas)
            mx.eval(self.garments[key])
            if self.cache_limit:
                mx.clear_cache()
        self.garments.move_to_end(key)
        if len(self.garments) > GARMENT_CACHE_SIZE:
            self.garments.popitem(last=False)
        self.garment_sha256, self.garment = key, self.garments[key]
        return hit

    def pixels(self, array):
        return (mx.array(array).astype(mx.float32) / 127.5 - 1).astype(self.dtype)

    def linear(self, src, name):
        return mx.addmm(self.weights[name + ".bias"], src, self.weights[name + ".weight"].T)

    def patch(self, src, name):
        stem = name + ".proj"
        weight = self.weights[stem + ".weight"].transpose(0, 2, 3, 1)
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

    def double(self, image, cloth, context, name, *, linear=None):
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
        attended = self.attn(q, k, v, self.both_positions)
        outputs = []
        for attn, (prefix, src, gate, shift, scale, mlp_gate) in zip(
                mx.split(attended, [cloth.shape[1]], 1), packs, strict=True):
            revised = src + gate * linear(attn, prefix + "_attn.proj")
            mlp = linear(self.normed(revised, scale, shift), prefix + "_mlp.0")
            outputs.append(revised + mlp_gate * linear(nn.gelu_approx(mlp), prefix + "_mlp.2"))
        return outputs[1], outputs[0]

    def yield_gpu(self, index, cancelled, *arrays):
        check_keyframe_cancelled(cancelled)
        if self.cooperative and (index + 1) % 4 == 0:
            mx.eval(*arrays)
            sleep(.002)

    def velocity(self, x, t, person, pose, cloth, labels, cancelled):
        a = self.patch(mx.concatenate((x, person, pose), axis=-1), "x_embedder")
        conditioning = self.condition(t, labels)
        context = nn.silu(conditioning)
        for index in range(4):
            a = self.single(a, context, self.rope, f"x_patch_mixer.{index}")
            self.yield_gpu(index, cancelled, a)
        for index in range(8):
            a, cloth = self.double(a, cloth, context, f"double_blocks.{index}")
            self.yield_gpu(index, cancelled, a, cloth)
        combined = mx.concatenate((cloth, a), 1)
        for index in range(16):
            combined = self.single(combined, context, self.both_positions, f"single_blocks.{index}")
            self.yield_gpu(index, cancelled, combined)
        before = combined[:, cloth.shape[1]:]
        shift, scale = mx.split(self.linear(context, "final_layer.adaLN_modulation.1")[:, None], 2, -1)
        value = self.linear(self.normed(before, scale, shift), "final_layer.linear")
        return value.reshape((x.shape[0], self.height, self.width, 3, PATCH, PATCH)).transpose(
            0, 1, 4, 2, 5, 3).reshape(x.shape)

    def euler(self, noise, person, pose, schedule, *, garment=None, label=1, guidance=1., cancelled=None, observe=None):
        value = noise
        tokens = self.garment if garment is None else garment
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
