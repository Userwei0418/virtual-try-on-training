"""Isolated scheduling experiment. Run high-cost linear projections in short MPS groups."""
import os
import runpy
from time import sleep

import torch
from torch.nn import functional as F

from training.fashn_v15 import FashnV15

base_linear = F.linear
base_velocity = FashnV15.velocity
TOKENS = int(os.environ.get("PFWARP_MPS_LINEAR_TOKENS", "768"))
PAUSE_SECONDS = float(os.environ.get("PFWARP_MPS_LINEAR_PAUSE_SECONDS", ".001"))


def chunked_linear(source, weight, bias=None):
    if (source.device.type != "mps" or source.ndim != 3 or source.shape[1] <= TOKENS
            or source.shape[1] * weight.numel() < 10_000_000_000):
        return base_linear(source, weight, bias)
    result = []
    for part in source.split(TOKENS, dim=1):
        result.append(base_linear(part.contiguous(), weight, bias))
        torch.mps.synchronize()
        sleep(PAUSE_SECONDS)
    return torch.cat(result, dim=1)


def cooperative_velocity(runtime, *args, **kwargs):
    if not runtime.cooperative:
        return base_velocity(runtime, *args, **kwargs)
    F.linear = chunked_linear
    try:
        return base_velocity(runtime, *args, **kwargs)
    finally:
        F.linear = base_linear


if __name__ == "__main__":
    FashnV15.velocity = cooperative_velocity
    runpy.run_module('engine.fashn_keyframe_worker', run_name='__main__')
