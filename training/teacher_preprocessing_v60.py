"""V6 Teacher conditioning variants shared by the local ablation and CUDA."""

import cv2
import numpy as np
from PIL import Image

from training.fashn_v15 import fit_canvas


def flat_lay(garment, *, tight=False):
    rgba = garment.convert("RGBA")
    alpha = rgba.getchannel("A")
    if tight:
        bounds = alpha.point(lambda value: 255 if value >= 128 else 0).getbbox()
        if bounds is None:
            raise ValueError("Garment has no opaque extent")
        rgba = rgba.crop(bounds)
        alpha = rgba.getchannel("A")
    return Image.composite(rgba.convert("RGB"), Image.new("RGB", rgba.size, "white"), alpha)


def category_label(category, *, explicit=False):
    """The FASHN embedding supports tops, bottoms and one-pieces only."""
    return 3 if explicit and category == "dress_upper" else 1


def person_condition(case, shape, *, replicate=False):
    if not replicate:
        return case["pixels"], case["hint"], case["active_box"]
    left, top, right, bottom = case["roi"]
    gray = np.array(case["rgb"][top:bottom, left:right], copy=True)
    gray[case["mask"]] = 127
    padded, active = fit_canvas(gray, shape, border=cv2.BORDER_REPLICATE)
    if active != case["active_box"]:
        raise ValueError("V6 conditioning changed active ROI geometry")
    return padded, case["hint"], active


def garment_canvas(garment, shape, *, white=False, tight=False):
    flat = flat_lay(garment, tight=tight)
    padding = (255, 255, 255) if white else (0, 0, 0)
    return fit_canvas(np.asarray(flat), shape, border=cv2.BORDER_CONSTANT, value=padding)[0]
