"""Profiles for the Colab runtimes supported by V1.1."""

GPU_ALLOWLIST = ("H100", "A100", "L4")
TEACHER_BATCH_SIZES = dict(zip(GPU_ALLOWLIST, (12, 8, 4), strict=True))


def gpu_profile(gpu, native_bf16):
    model = next((name for name in GPU_ALLOWLIST if name in gpu), None)
    if model is None:
        raise RuntimeError(f"Expected a Colab H100, A100 or L4, got {gpu}")
    if not native_bf16:
        raise RuntimeError(f"Native CUDA BF16 is required, got {gpu}")
    return model
