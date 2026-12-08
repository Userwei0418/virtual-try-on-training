"""FP16 FASHN Fast-LoRA on Core ML CPU/Neural Engine for the local keyframe worker."""
from collections import OrderedDict
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import coremltools as ct
import cv2
import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

from training.archive import sha256, write_json
from training.distill_fashn_lora import adapter_target
from training.fashn_v15 import (BASE_SHA256, GARMENT_CACHE_SIZE, NOISE_VERSION, FashnV15, fit_canvas,
                              check_keyframe_cancelled, garment_identity, native_rope_grid, pack_noise, upstream)

HIDDEN, HEADS = 1280, 10
FP16 = np.float16
UNITS = ct.ComputeUnit.CPU_AND_NE
TARGET = getattr(ct.target, "macOS26", ct.target.macOS15)
SUBSETS = (("x_patch_mixer", 4), ("double_blocks", 8), ("single_blocks", 16))


class Rotation(nn.Module):
    def __init__(self, frequencies, count):
        super().__init__()
        self.register_buffer("cosine", frequencies[..., 0, 0])
        self.register_buffer("sine", frequencies[..., 1, 0])
        self.count = count

    def rotate(self, value):
        x, y = value.float().reshape(1, HEADS, self.count, 64, 2).unbind(-1)
        first = self.cosine * x - self.sine * y
        second = self.sine * x + self.cosine * y
        return torch.stack((first, second), -1).reshape(1, HEADS, self.count, 128).type_as(value)

    def forward(self, q, k, v):
        attention = F.scaled_dot_product_attention(self.rotate(q), self.rotate(k), v)
        return attention.transpose(1, 2).reshape(1, self.count, HIDDEN)


def normalized_qkv(value, norm, count):
    q, k, v = value.reshape(1, count, 3, HEADS, 128).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = norm(q, k, v)
    return q, k, v


class StaticSingles(nn.Module):
    def __init__(self, blocks, frequencies, count):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.attention = Rotation(frequencies, count)
        self.count = count

    def forward(self, tokens, conditioning):
        condition = F.silu(conditioning)
        for b in self.blocks:
            shift, scale, gate = b.modulation.lin(condition)[:, None].chunk(3, -1)
            encoded = b.linear1((1 + scale) * b.pre_norm(tokens) + shift)
            qkv, mlp = encoded.split((3840, 5120), -1)
            attended = self.attention(*normalized_qkv(qkv, b.norm, self.count))
            tokens = tokens + gate * b.linear2(torch.cat((attended, b.mlp_act(mlp)), -1))
        return tokens


class StaticDoubles(nn.Module):
    def __init__(self, blocks, frequencies, count):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.count = count
        self.attention = Rotation(frequencies, 2 * count)

    def forward(self, image, garment, conditioning):
        condition = F.silu(conditioning)
        for b in self.blocks:
            im = b.img_mod.lin(condition)[:, None].chunk(6, -1)
            ga = b.txt_mod.lin(condition)[:, None].chunk(6, -1)
            i = normalized_qkv(b.img_attn.qkv((1 + im[1]) * b.img_norm1(image) + im[0]), b.img_attn.norm, self.count)
            g = normalized_qkv(b.txt_attn.qkv((1 + ga[1]) * b.txt_norm1(garment) + ga[0]), b.txt_attn.norm, self.count)
            out = self.attention(*(torch.cat((earlier, later), 2) for earlier, later in zip(g, i, strict=True)))
            ga_out, im_out = out.split((self.count, self.count), 1)
            image = image + im[2] * b.img_attn.proj(im_out)
            image = image + im[5] * b.img_mlp((1 + im[4]) * b.img_norm2(image) + im[3])
            garment = garment + ga[2] * b.txt_attn.proj(ga_out)
            garment = garment + ga[5] * b.txt_mlp((1 + ga[4]) * b.txt_norm2(garment) + ga[3])
        return image, garment


def load_part(net, weights, prefix, adapters=None, rank=0, scale=1.):
    state = {}
    for name in net.state_dict():
        key = f"{prefix}.{name}"
        weight = weights.get_tensor(key)
        layer = key.removesuffix(".weight")
        if adapters is not None and key.endswith(".weight") and adapter_target(layer):
            up, down = adapters.pop(f"{layer}.up", None), adapters.pop(f"{layer}.down", None)
            if up is None or down is None:
                raise ValueError(f"Incomplete Fast-LoRA layer {layer}")
            if up.shape != (weight.shape[0], rank) or down.shape != (rank, weight.shape[1]):
                raise ValueError(f"Fast-LoRA shape mismatch at {layer}")
            weight = (weight.half().float() + scale * (up.float() @ down.float())).half()
        state[name] = weight.float()
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False)


def positions(modules, shape, rope_scale=1.):
    height, width = (size // 12 for size in shape)
    _, ids = modules.prepare(torch.empty((1, 1, height, width)))
    ids = native_rope_grid(ids, shape, 12, rope_scale)
    embed = modules.EmbedND(128, 10000, (16, 56, 56))
    return embed(ids), embed(torch.cat((ids, ids), 1))


def convert_part(package, module, examples, inputs, outputs):
    if package.is_dir():
        return
    with torch.inference_mode():
        traced = torch.jit.trace(module, examples, check_trace=False)
    program = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=TARGET,
                         compute_units=UNITS, compute_precision=ct.precision.FLOAT16, skip_model_load=True,
                         inputs=[ct.TensorType(name=name, shape=tuple(value.shape), dtype=FP16)
                                 for name, value in zip(inputs, examples, strict=True)],
                         outputs=[ct.TensorType(name=name, dtype=FP16) for name in outputs])
    with TemporaryDirectory(dir=package.parent) as folder:
        temporary = Path(folder) / package.name
        program.save(str(temporary))
        temporary.replace(package)
    print(f"Prepared FASHN Core ML {package.stem}", flush=True)


def compile_segments(weights, lora, directory, modules, shape, count, rank, scale, rope_scale=1.):
    original, combined = positions(modules, shape, rope_scale)
    conditioning = torch.zeros((1, HIDDEN))
    patch = torch.zeros((1, count, HIDDEN))
    both = torch.zeros((1, 2 * count, HIDDEN))
    adapters = load_file(lora)
    with safe_open(weights, framework="pt", device="cpu") as base:
        for category, depth in SUBSETS:
            for first in range(0, depth, 2):
                is_double = category == "double_blocks"
                blocks = []
                for index in range(first, first + 2):
                    part = (modules.DoubleStreamBlock(HIDDEN, HEADS, 4., True) if is_double
                            else modules.SingleStreamBlock(HIDDEN, HEADS))
                    blocks.append(load_part(part, base, f"{category}.{index}", adapters, rank, scale))
                package = directory / f"{category}-{first}.mlpackage"
                if is_double:
                    convert_part(package, StaticDoubles(blocks, combined, count).eval(),
                                 (patch, patch, conditioning), ("image_tokens", "garment_tokens", "timestep"),
                                 ("image_out", "garment_out"))
                else:
                    is_patch = category == "x_patch_mixer"
                    length = count if is_patch else 2 * count
                    attention = original if is_patch else combined
                    convert_part(package, StaticSingles(blocks, attention, length).eval(),
                                 (patch if is_patch else both, conditioning), ("tokens", "timestep"), ("tokens_out",))
    if adapters:
        raise ValueError("Fast-LoRA includes layers outside the pinned FASHN architecture")


class FashnCoreML:
    def __init__(self, weights, lora, garment, shape, source, cache, *, agnostic_mode=None):
        modules, pose, self.utils = upstream(source)
        self.modules, self.shape = modules, tuple(shape)
        self.agnostic_mode = agnostic_mode
        self.agnostic_parser = self.agnostic_poses = None
        self.pad_mode = "zero" if agnostic_mode == "v53" else "legacy"
        self.device, self.dtype = "cpu", torch.float16
        rope_scale = 1.5 if agnostic_mode == "v53" and self.shape == (576, 384) else 1.
        self.count = (shape[0] // 12) * (shape[1] // 12)
        with safe_open(lora, framework="pt") as file:
            self.settings = file.metadata() or {}
        if (self.settings.get("base_sha256") != BASE_SHA256 or self.settings.get("noise_version") != NOISE_VERSION
                or self.settings.get("guidance") != "1.0" or self.settings.get("steps") not in ("3", "4")):
            raise ValueError("Fast-LoRA must match the pinned FASHN base, portable seed and 3–4 step sampler")
        if agnostic_mode and (self.settings.get("agnostic_mode"), self.settings.get("pad_mode")) != (agnostic_mode, "zero"):
            raise ValueError("Core ML adapter does not match agnostic conditioning")
        self.steps = int(self.settings["steps"])
        self.schedule = self.utils.get_rf_schedule(num_steps=self.steps, mu=1.5)
        self.lora_sha256 = sha256(lora)
        suffix = "-agnostic" if agnostic_mode else ""
        directory = cache / f"{self.lora_sha256}-{shape[0]}x{shape[1]}-v1{suffix}"
        directory.mkdir(parents=True, exist_ok=True)
        weights_file = weights / "model.safetensors"
        with (directory / ".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ready = directory / "ready.json"
            packages = [directory / f"{category}-{first}.mlpackage" for category, depth in SUBSETS
                        for first in range(0, depth, 2)]
            if not ready.is_file() or not all(package.is_dir() for package in packages):
                rank = int(self.settings["rank"])
                scale = float(self.settings["alpha"]) / rank
                compile_segments(weights_file, lora, directory, modules, self.shape, self.count, rank, scale, rope_scale)
                write_json(ready, {"lora_sha256": self.lora_sha256, "base_sha256": BASE_SHA256, "shape": list(shape)})

        self.detector = pose.DWposeDetector(checkpoints_dir=str(weights / "dwpose"), device="cpu")
        self.draw_pose = pose.draw_pose
        self.segments = {category: [
            ct.models.MLModel(str(directory / f"{category}-{first}.mlpackage"), compute_units=UNITS)
            for first in range(0, depth, 2)] for category, depth in SUBSETS}
        with safe_open(weights_file, framework="pt", device="cpu") as file:
            self.x_embedder = load_part(modules.PatchEmbed(shape, 12, 7, HIDDEN, flatten=False), file, "x_embedder")
            self.garment_embedder = load_part(modules.PatchEmbed(shape, 12, 4, HIDDEN, flatten=False), file, "garment_embedder")
            embed_time = load_part(modules.TimestepEmbedder(HIDDEN), file, "t_embedder")
            self.final_layer = load_part(modules.LastLayer(HIDDEN, 432), file, "final_layer")
            tag = file.get_tensor("y_embedder.weight")[1:2].half()
        self._garment_cache = OrderedDict()
        self.set_garment(garment)
        with torch.inference_mode():
            self.conditions = []
            for time in self.schedule[:-1]:
                stamp = modules.timestep_embedding(torch.tensor([time], dtype=torch.float16), 256)
                encoded = embed_time.mlp.in_layer(stamp.float()).half()
                vector = embed_time.mlp.out_layer(F.silu(encoded).float()).half() + tag
                self.conditions.append(vector.numpy())

    @torch.inference_mode()
    def set_garment(self, garment):
        key = garment_identity(garment)
        hit = key in self._garment_cache
        if hit:
            self._garment_cache.move_to_end(key)
        else:
            rgba = garment.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            border = cv2.BORDER_CONSTANT if self.pad_mode == "zero" else cv2.BORDER_REFLECT_101
            pixels, _ = fit_canvas(np.asarray(rgb), self.shape, border=border)
            colors = self.tensor(pixels[None]).float()
            pose = torch.full((1, 1, *self.shape), -1.)
            tokens = self.garment_embedder(torch.cat((colors, pose), 1)).flatten(2).transpose(1, 2)
            self._garment_cache[key] = tokens.half().numpy()
            if len(self._garment_cache) > GARMENT_CACHE_SIZE:
                self._garment_cache.popitem(last=False)
        self.flat = self._garment_cache[key]
        self.garment_sha256 = key
        return hit

    @staticmethod
    def tensor(images):
        return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div(127.5).sub(1).half()

    @torch.inference_mode()
    def euler(self, noise, person, pose, steps=None, guidance=1., *, cancelled=None):
        if steps not in (None, self.steps) or guidance != 1.:
            raise ValueError("Core ML accepts only its configured CFG-free sampling schedule")
        value = noise
        for t, end, vector in zip(self.schedule[:-1], self.schedule[1:], self.conditions, strict=True):
            check_keyframe_cancelled(cancelled)
            image = self.x_embedder(torch.cat((value, person, pose), 1).float()).flatten(2).transpose(1, 2).half().numpy()
            garment = self.flat
            for model in self.segments["x_patch_mixer"]:
                image = model.predict({"tokens": image, "timestep": vector})["tokens_out"]
            for model in self.segments["double_blocks"]:
                out = model.predict({"image_tokens": image, "garment_tokens": garment, "timestep": vector})
                image, garment = out["image_out"], out["garment_out"]
            tokens = np.concatenate((garment, image), axis=1)
            for model in self.segments["single_blocks"]:
                tokens = model.predict({"tokens": tokens, "timestep": vector})["tokens_out"]
            image_tokens = torch.from_numpy(tokens[:, self.count:]).float()
            packed = self.final_layer(image_tokens, torch.from_numpy(vector).float()).half()
            packed = packed.transpose(1, 2).reshape((1, 432, self.shape[0] // 12, self.shape[1] // 12))
            magnitude = self.utils.unpack_images(packed, 12)
            value = value + (end - t) * magnitude
        return value

    zero_padded_condition = FashnV15.zero_padded_condition
    generate_agnostic = FashnV15.generate_agnostic
    images = staticmethod(FashnV15.images)

    def generate(self, images, seeds, steps, guidance=1., *, top_anchored=None, align_pose=None, cancelled=None):
        if len(images) != 1 or len(seeds) != 1 or steps != self.steps or guidance != 1.:
            raise ValueError("The Core ML worker expects one frame using the selected CFG-free schedule")
        person, points, padding = FashnV15.condition_pixels(self, images, top_anchored=top_anchored, align_pose=align_pose)
        noise = pack_noise(seeds, self.shape, "cpu", torch.float16)
        value = self.euler(noise, self.tensor(person), self.tensor(points), cancelled=cancelled)
        return FashnV15.images(value, padding, [images[0].shape[:2]]), points
