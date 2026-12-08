"""Replay the official native preprocessing and noise with the MLX sampler."""

import mlx.core as mx
import numpy as np
import torch

from fashn_vton import TryOnPipeline
from fashn_vton.preprocessing import AspectPreserveResize, ResizePad
from fashn_vton.utils import get_rf_schedule, setup_logger, tensor_to_pil


class OfficialMLX(TryOnPipeline):
    def __init__(self, runtime, weights):
        self.runtime = runtime
        self.weights_dir = str(weights.resolve())
        self.logger = setup_logger("FASHN-MLX-reference")
        self.device = torch.device("cpu")
        self.inference_dtype = torch.float32
        self.noise = None
        self._setup_pose_model()
        self._setup_hp_model()
        height, width = runtime.shape
        self.pre_resize = AspectPreserveResize((max(height, width),)*2, mode="fit", backend="pil")
        self.resize_pad_fn = ResizePad((width, height), backend="opencv")

    def _sample(self, *, ca_images, garment_images, person_poses, garment_poses, garment_categories,
                num_timesteps, guidance_scale, skip_cfg_last_n_steps):
        if self.noise is None or skip_cfg_last_n_steps != 1:
            raise ValueError("MLX reference requires matched official noise and one skipped CFG step")

        def channels(tensor):
            return mx.array(tensor.permute(0, 2, 3, 1).contiguous().numpy(), dtype=self.runtime.dtype)

        tokens = self.runtime.patch(channels(torch.cat((garment_images, garment_poses), dim=1)), "garment_embedder")
        noise = mx.array(self.noise.transpose(0, 2, 3, 1), dtype=self.runtime.dtype)
        schedule = get_rf_schedule(num_steps=num_timesteps, mu=1.5)
        values = self.runtime.euler(noise, channels(ca_images), channels(person_poses), schedule,
                                    garment=tokens, label=int(garment_categories.item()), guidance=guidance_scale)
        out = np.array(values.astype(mx.float32)).transpose(0, 3, 1, 2)
        if not np.isfinite(out).all():
            raise FloatingPointError("Native MLX parity sample contained non-finite pixels")
        return [tensor_to_pil(image, unnormalize=True) for image in torch.from_numpy(out).float().clamp_(-1, 1)]
