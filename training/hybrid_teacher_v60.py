"""Half-body framing and the official FASHN recipe with conditional contour erasure."""

from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from engine.livemirror_engine import body_context, half_body_roi, sized_maps
from training.agnostic_v52 import body_landmarks, crop_points
from training.agnostic_v53 import apache2_clothing_agnostic_v53
from training.fashn_v15 import upstream
from training.garment_shape_v60 import garment_shape
from training.teacher_preprocessing_v60 import flat_lay


class HybridConditioner:
    def __init__(self, parser, detector, source):
        self.parser, self.detector, self.source = parser, detector, source
        _, self.pose, self.utils = upstream(source)
        # Loading the utilities directly avoids initializing the upstream parser.
        spec = spec_from_file_location("_v60_pinned_fashn_transforms", Path(source) / "preprocessing/transforms.py")
        self.transforms = module_from_spec(spec)
        spec.loader.exec_module(self.transforms)

    def prepare(self, rgb, points, category, *, known_outerwear=False, parse=None, preserve_hem=True,
                repair_shape=False, sleeveless=False, erase_neckline=False, scene_keepout=None, target_sleeve=None):
        height, width = rgb.shape[:2]
        if parse is None:
            parse = self.parser(rgb)
        old_maps = sized_maps(parse, (width, height))
        roi = half_body_roi(parse, points, width, height, preserve_hem=preserve_hem, chest_up=target_sleeve is not None)
        if repair_shape and category in ("hoodie_sweatshirt", "polo"):
            roi = collar_context(roi, points, width, height)
        x0, y0, x1, y1 = roi
        roi_width, roi_height = x1 - x0, y1 - y0
        rgb_roi = rgb[y0:y1, x0:x1]
        extension = 0
        if target_sleeve is not None and y1 >= height - 6:
            framing = body_context(points, width, height)
            if framing["chest_up_supported"] and not framing["half_body_supported"]:
                target_height = ceil(framing["shoulder_y_px"] - y0 + 1.75 * framing["shoulder_span_px"])
                extension = max(0, target_height - roi_height)
        model_height = roi_height + extension
        if extension:
            rgb_roi = cv2.copyMakeBorder(rgb_roi, 0, extension, 0, 0, cv2.BORDER_REPLICATE)
        converter = self.transforms.AspectPreserveResize(target_size=(864, 864), mode="fit", backend="pil")
        official = np.asarray(converter(Image.fromarray(rgb_roi), allow_upsampling=False))
        local = crop_points(points, roi, width, height)
        if extension:
            local[local[:, 1] > 1., 3] = 0.
            local[:, 1] *= roi_height / model_height
        bgr = official[..., ::-1].copy()
        dwpose = self.detector.from_landmarks(bgr, local) if hasattr(self.detector, "from_landmarks") else self.detector(bgr)
        local = body_landmarks(dwpose, local)
        visible_pose = local.copy()
        if extension:
            visible_pose[:, 1] *= model_height / roi_height
            visible_pose[visible_pose[:, 1] > 1., 3] = 0.
        case = {"rgb": rgb, "old_parse": parse, "old_maps": old_maps, "roi": roi, "roi_landmarks": visible_pose,
                "framing": body_context(visible_pose, roi_width, roi_height), "virtual_extension": extension}
        evidence = garment_shape(case, old_maps, category)
        covered = [item["clothes"] for item in evidence["forearms"]]
        erase = category == "tank_top" and (known_outerwear or any(value >= .48 for value in covered))
        region_maps = old_maps[y0:y1, x0:x1].transpose(2, 0, 1)
        if extension:
            region_maps = np.pad(region_maps, ((0, 0), (0, extension), (0, 0)), mode="edge")
        maps = sized_maps(region_maps, (official.shape[1], official.shape[0])).transpose(2, 0, 1)

        def restore(mask):
            restored = cv2.resize(mask.astype(np.uint8), (roi_width, model_height), interpolation=cv2.INTER_NEAREST)
            return restored[:roi_height] != 0

        changed, erased, identity, exclude = apache2_clothing_agnostic_v53(
            official, maps, dwpose, local, source=self.source, hem_margin=.42 if preserve_hem else .12)
        if scene_keepout is not None:
            scene_region = scene_keepout[y0:y1, x0:x1].astype(np.uint8)
            if extension:
                scene_region = cv2.copyMakeBorder(scene_region, 0, extension, 0, 0, cv2.BORDER_REPLICATE)
            visible_scene = cv2.resize(scene_region, official.shape[1::-1], interpolation=cv2.INTER_NEAREST) != 0
            exclude |= visible_scene
            erased &= ~visible_scene
        erasure_pixels = int(erased.sum()) if erase else 0
        if repair_shape and (category == "tank_top" or sleeveless):
            contour = sleeveless_contour(maps, local, exclude, erase_neckline=erase_neckline)
            changed = official.copy()
            changed[contour] = 127
            erased |= contour
            erase = bool(contour.any())
            erasure_pixels = int(contour.sum())
        if target_sleeve is not None:
            from training.experience_v70 import localized_erasure
            sleeves = localized_erasure(maps, local, exclude, target_sleeve)
            changed = official.copy()
            changed[sleeves] = 127
            erase = bool(sleeves.any())
            erased |= sleeves
            erasure_pixels = int(sleeves.sum())
            case["sleeve_erasure"] = restore(sleeves)

        case.update(official_rgb=official, conditioned_rgb=changed if erase else official,
                    person_pose=self.pose.draw_pose(dwpose, official.shape[0], official.shape[1], grayscale=True),
                    mask=restore(erased), identity=restore(identity), exclusion=restore(exclude),
                    contour_erasure=erase, condition_erasure_pixels=erasure_pixels,
                    source_forearm_clothes=covered, known_outerwear=known_outerwear)
        return case

    def scene_canvas(self, case, shape):
        height, width = shape
        padding = self.transforms.ResizePad((width, height), backend="opencv")
        scene = padding(case["conditioned_rgb"], mem_padding=True)
        pose = padding(case["person_pose"], interpolation=cv2.INTER_NEAREST_EXACT)
        return scene, pose[..., None], padding

    @staticmethod
    def restore_scene(case, image, padding):
        left, top, right, bottom = case["roi"]
        height = bottom - top
        restored = padding.unpad(image).resize((right - left, height + case.get("virtual_extension", 0)),
                                               Image.Resampling.BICUBIC)
        return np.asarray(restored)[:height]

    def garment_canvas(self, cloth, shape):
        height, width = shape
        padding = self.transforms.ResizePad((width, height), backend="opencv")
        garment = np.asarray(self.transforms.AspectPreserveResize((864, 864), mode="fit", backend="pil")(
            flat_lay(cloth), allow_upsampling=False))
        garment_pose = self.pose.draw_pose(self.utils.get_dummy_dw_keypoints(), garment.shape[0], garment.shape[1], grayscale=True)
        cloth_pixels = padding(garment)
        cloth_pose = padding(garment_pose, interpolation=cv2.INTER_NEAREST_EXACT)
        return cloth_pixels, cloth_pose[..., None]

    def garment_foreground(self, cloth, shape):
        height, width = shape
        alpha = cloth.convert("RGBA").getchannel("A")
        alpha = self.transforms.AspectPreserveResize((864, 864), mode="fit", backend="pil")(
            alpha, allow_upsampling=False)
        padding = self.transforms.ResizePad((width, height), backend="opencv")
        return padding(np.asarray(alpha), interpolation=cv2.INTER_NEAREST_EXACT) >= 128

    def canvas(self, case, cloth, shape):
        scene, pose, padding = self.scene_canvas(case, shape)
        cloth_pixels, cloth_pose = self.garment_canvas(cloth, shape)
        return scene, pose, cloth_pixels, cloth_pose, padding


def collar_context(roi, points, width, height):
    context = body_context(points, width, height)
    span = context["shoulder_span_px"]
    if span < 20 or points[11:13, 3].min() < .35:
        return roi
    left, top, right, bottom = roi
    shoulder_y = context["shoulder_y_px"]
    margin = round(.105*span)
    return (max(0, left-margin), max(0, min(top-margin, round(shoulder_y-1.15*span))),
            min(width, right+margin), min(height, max(bottom, round(shoulder_y+1.68*span))))


def sleeveless_contour(maps, points, keepout, *, erase_neckline=False):
    """Erase source sleeve fabric along visible arms while retaining skin and torso context."""
    background, _, skin, _, clothes, _ = maps
    height, width = clothes.shape
    coords = points[:, :2] * (width-1, height-1)
    valid = (points[:, 3] >= .35) & np.isfinite(points[:, :2]).all(axis=1)
    valid &= ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all(axis=1)
    if not valid[11:13].all():
        return np.zeros((height, width), bool)
    span = np.linalg.norm(coords[11]-coords[12])
    arm = np.zeros_like(clothes, dtype=np.uint8)
    for shoulder, elbow, wrist in ((11, 13, 15), (12, 14, 16)):
        if valid[elbow]:
            # Start near the outer shoulder seam and follow the actual arm angle.
            start = coords[shoulder] + .10*(coords[elbow]-coords[shoulder])
            cv2.line(arm, tuple(np.rint(start).astype(int)), tuple(np.rint(coords[elbow]).astype(int)),
                     1, max(3, round(.36*span)))
        if valid[elbow] and valid[wrist]:
            cv2.line(arm, tuple(np.rint(coords[elbow]).astype(int)), tuple(np.rint(coords[wrist]).astype(int)),
                     1, max(3, round(.28*span)))
    sleeve = (arm != 0) & (clothes >= .28) & (background <= .42)
    if erase_neckline:
        # A strapless or thin-strap reference needs the old shoulder yoke and
        # collar removed as one region. Retain original bare skin and occluders.
        center = np.rint(coords[11:13].mean(axis=0)).astype(int)
        yoke = np.zeros_like(arm)
        cv2.ellipse(yoke, tuple(center), (max(1, round(.66*span)), max(1, round(.39*span))),
                    0, 0, 360, 1, -1)
        sleeve |= (yoke != 0) & (clothes >= .28) & (background <= .42)
    rim = max(1, round(.022*span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*rim+1, 2*rim+1))
    expanded = cv2.dilate(sleeve.astype(np.uint8), kernel) != 0
    bare_skin = (skin >= .50) & (clothes < .24)
    return expanded & ~bare_skin & ~keepout & (background <= .58)
