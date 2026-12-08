"""Regression checks for natural scene edges and rectangular padding spill."""

import unittest

import numpy as np
from PIL import Image

from training.fashn_v15 import fit_canvas
from training.garment_shape_v60 import garment_shape
from training.teacher_preprocessing_v60 import garment_canvas, person_condition
from training.teacher_v60 import black_pad_spill, seam_rgb


class TeacherV60QualityTests(unittest.TestCase):
    def test_existing_window_edge_is_not_a_disocclusion_seam(self):
        rgb = np.full((40, 48, 3), 178, dtype=np.uint8)
        rgb[:, 24:] = 93
        erased = np.zeros(rgb.shape[:2], dtype=bool)
        erased[:, 24:] = True
        alpha = erased.astype(np.float32)
        maps = np.zeros((*erased.shape, 6), dtype=np.float32)
        maps[..., 0] = 1
        self.assertEqual(seam_rgb(rgb, rgb, erased, alpha, maps, maps), 0.)
        changed = rgb.copy()
        changed[:, 24:] = 52
        self.assertGreater(seam_rgb(rgb, changed, erased, alpha, maps, maps), 12.)

    def test_bright_garment_black_padding_band_is_rejected(self):
        source = np.full((100, 120, 3), 135, dtype=np.uint8)
        new = source.copy()
        new[77:, 12:108] = 3
        alpha = np.ones(source.shape[:2], dtype=np.float32)
        clothes = alpha.copy()
        pale = Image.new("RGBA", (72, 66), (195, 210, 190, 255))
        self.assertEqual(black_pad_spill(source, new, new, alpha, clothes, pale), 23 * 96)
        dark = Image.new("RGBA", (72, 66), (12, 13, 14, 255))
        self.assertEqual(black_pad_spill(source, new, new, alpha, clothes, dark), 0)

    def test_textured_dark_stripe_has_no_padding_core(self):
        source = np.full((100, 120, 3), 135, dtype=np.uint8)
        new = source.copy()
        new[77:, 12:108] = (9, 12, 18)
        new[98:, 12:108] = 3
        alpha = np.ones(source.shape[:2], dtype=np.float32)
        garment = Image.new("RGBA", (72, 66), (54, 52, 55, 255))
        self.assertEqual(black_pad_spill(source, new, new, alpha, alpha, garment), 0)

    def test_white_and_replicated_padding_preserve_active_content(self):
        source = np.full((32, 64, 3), 172, dtype=np.uint8)
        mask = np.zeros((32, 64), dtype=bool)
        mask[10:20, 20:40] = True
        gray = source.copy()
        gray[mask] = 127
        canvas, active = fit_canvas(gray, (72, 48), border=0)
        hint = np.zeros((72, 48, 1), dtype=np.uint8)
        case = {"rgb": source, "roi": (0, 0, 64, 32), "mask": mask,
                "pixels": canvas, "hint": hint, "active_box": active}
        changed, pose, (x, y, w, h) = person_condition(case, (72, 48), replicate=True)
        np.testing.assert_array_equal(changed[y:y+h, x:x+w], canvas[y:y+h, x:x+w])
        self.assertEqual(int(changed[0, 0, 0]), 172)
        self.assertIs(pose, hint)
        garment = Image.new("RGBA", (64, 32), (34, 52, 16, 255))
        black = garment_canvas(garment, (72, 48))
        white = garment_canvas(garment, (72, 48), white=True)
        self.assertEqual(int(white[0, 0, 0]), 255)
        np.testing.assert_array_equal(white[y:y+h, x:x+w], black[y:y+h, x:x+w])

    def test_shape_measurements_flag_visible_sleeve_and_neck_errors(self):
        points = np.zeros((33, 4), dtype=np.float32)
        for index, x, y in ((11, 38, 35), (12, 88, 35), (13, 16, 49), (14, 110, 49)):
            points[index] = (x / 127, y / 127, 0, .99)
        case = {"roi": (0, 0, 128, 128), "roi_landmarks": points}
        maps = np.zeros((128, 128, 6), dtype=np.float32)
        maps[..., 4] = 1.
        tank = garment_shape(case, maps, "tank_top")
        self.assertIn("sleeve_type_mismatch", tank["strong_mismatch_reasons"])
        maps[34:67, 53:73, 4] = 0.
        maps[34:67, 53:73, 2] = 1.
        polo = garment_shape(case, maps, "polo")
        self.assertIn("neckline_open_too_deep", polo["strong_mismatch_reasons"])


if __name__ == "__main__":
    unittest.main()
