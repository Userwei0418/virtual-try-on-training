"""Profiles for the Colab runtimes supported by V1.1."""

import re

GPU_ALLOWLIST = ("H100", "A100", "L4")
TEACHER_BATCH_SIZES = dict(zip(GPU_ALLOWLIST, (12, 8, 4), strict=True))
V531_TEACHER_BATCHES = {"H100": 10, "A100": 8, "L4": 3, "T4": 2}


def v531_cuda_profile(device):
    import torch

    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("V5.3.1 diffusion requires an independent CUDA worker")
    name = torch.cuda.get_device_name(device)
    model = next((key for key in V531_TEACHER_BATCHES if re.search(rf"\b{key}\b", name)), None)
    if model is None:
        raise RuntimeError(f"Unapproved V5.3.1 CUDA GPU: {name}")
    dtype = cuda_amp_dtype(device)
    expected = torch.float16 if model == "T4" else torch.bfloat16
    if dtype != expected:
        raise RuntimeError(f"Native precision check failed for {name}: {dtype} != {expected}")
    return {"gpu": name, "gpu_class": model, "dtype": str(dtype), "default_teacher_batch": V531_TEACHER_BATCHES[model]}


def cuda_amp_dtype(device=None):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 2 requires a CUDA GPU")
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def gpu_profile(gpu, native_bf16):
    model = next((name for name in GPU_ALLOWLIST if name in gpu), None)
    if model is None:
        raise RuntimeError(f"Expected a Colab H100, A100 or L4, got {gpu}")
    if not native_bf16:
        raise RuntimeError(f"Native CUDA BF16 is required, got {gpu}")
    return model
