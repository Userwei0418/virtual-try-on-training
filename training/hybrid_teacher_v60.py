"""Half-body framing and the official FASHN recipe with conditional contour erasure."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from engine.livemirror_engine import body_context, half_body_roi, sized_maps
from training.agnostic_v52 import body_landmarks
from training.agnostic_v53 import apache2_clothing_agnostic_v53
from training.evaluate_agnostic_v52 import crop_points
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

    def prepare(self, rgb, points, category, *, known_outerwear=False):
        height, width = rgb.shape[:2]
        parse = self.parser(rgb)
        old_maps = sized_maps(parse, (width, height))
        roi = half_body_roi(parse, points, width, height)
        x0, y0, x1, y1 = roi
        rgb_roi = rgb[y0:y1, x0:x1]
        converter = self.transforms.AspectPreserveResize(target_size=(864, 864), mode="fit", backend="pil")
        official = np.asarray(converter(Image.fromarray(rgb_roi), allow_upsampling=False))
        dwpose = self.detector(official[..., ::-1].copy())
        local = body_landmarks(dwpose, crop_points(points, roi, width, height))
        case = {"rgb": rgb, "old_parse": parse, "old_maps": old_maps, "roi": roi, "roi_landmarks": local,
                "framing": body_context(local, x1-x0, y1-y0)}
        evidence = garment_shape(case, old_maps, category)
        covered = [item["clothes"] for item in evidence["forearms"]]
        erase = category == "tank_top" and (known_outerwear or any(value >= .48 for value in covered))
        region_maps = old_maps[y0:y1, x0:x1].transpose(2, 0, 1)
        maps = sized_maps(region_maps, (official.shape[1], official.shape[0])).transpose(2, 0, 1)
        changed, erased, identity, exclude = apache2_clothing_agnostic_v53(official, maps, dwpose, local, source=self.source)

        def restore(mask):
            return cv2.resize(mask.astype(np.uint8), (x1-x0, y1-y0), interpolation=cv2.INTER_NEAREST) != 0

        case.update(official_rgb=official, conditioned_rgb=changed if erase else official,
                    person_pose=self.pose.draw_pose(dwpose, official.shape[0], official.shape[1], grayscale=True),
                    mask=restore(erased), identity=restore(identity), exclusion=restore(exclude),
                    contour_erasure=erase, source_forearm_clothes=covered, known_outerwear=known_outerwear)
        return case

    def canvas(self, case, cloth, shape):
        height, width = shape
        padding = self.transforms.ResizePad((width, height), backend="opencv")
        garment = np.asarray(self.transforms.AspectPreserveResize((864, 864), mode="fit", backend="pil")(
            flat_lay(cloth), allow_upsampling=False))
        garment_pose = self.pose.draw_pose(self.utils.get_dummy_dw_keypoints(), garment.shape[0], garment.shape[1], grayscale=True)
        scene = padding(case["conditioned_rgb"], mem_padding=True)
        pose = padding(case["person_pose"], interpolation=cv2.INTER_NEAREST_EXACT)
        cloth_pixels = padding(garment)
        cloth_pose = padding(garment_pose, interpolation=cv2.INTER_NEAREST_EXACT)
        return scene, pose[..., None], cloth_pixels, cloth_pose[..., None], padding
