import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from engine.livemirror_engine import decode_agnostic_keyframe, encode_agnostic_keyframe, has_visible_torso
from training.agnostic_v53 import (agnostic_edit_matte, apache2_clothing_agnostic_v53, harmonic_background,
                                  strict_identity_keepout, visible_roi_v53)
from training.hardware import v531_cuda_profile


class AgnosticV53Test(unittest.TestCase):
    def test_binary_transport_and_pose_guard(self):
        rgb = np.full((24, 40, 3), 90, dtype=np.uint8)
        erased = np.zeros(rgb.shape[:2], dtype=bool)
        exclusion = np.zeros_like(erased)
        erased[12:, 5:25] = True
        exclusion[:12, 5:25] = True
        output, actual_erase, actual_exclusion = decode_agnostic_keyframe(
            encode_agnostic_keyframe(rgb, erased, exclusion), rgb.shape)
        np.testing.assert_array_equal(output, rgb)
        np.testing.assert_array_equal(actual_erase, erased)
        np.testing.assert_array_equal(actual_exclusion, exclusion)
        pose = np.zeros((33, 4), dtype=np.float32)
        pose[11] = (.22, .9, 0, .9)
        pose[12] = (.78, .9, 0, .9)
        self.assertFalse(has_visible_torso(pose, 1280, 720))
        pose[11:13, 1] = .45
        self.assertTrue(has_visible_torso(pose, 1280, 720))

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.get_device_name")
    @patch("training.hardware.cuda_amp_dtype")
    def test_verified_accelerators_use_native_dtype_and_batch(self, dtype, name, _available):
        expected = (("NVIDIA H100 80GB HBM3", "H100", torch.bfloat16, 10),
                    ("NVIDIA A100-SXM4-40GB", "A100", torch.bfloat16, 8),
                    ("NVIDIA L4", "L4", torch.bfloat16, 3), ("Tesla T4", "T4", torch.float16, 2))
        for model, kind, precision, batch in expected:
            with self.subTest(gpu=model):
                name.return_value = model
                dtype.return_value = precision
                profile = v531_cuda_profile("cuda:0")
                self.assertEqual((profile["gpu_class"], profile["dtype"], profile["default_teacher_batch"]),
                                 (kind, str(precision), batch))
        dtype.return_value = torch.bfloat16
        with self.assertRaisesRegex(RuntimeError, "Native precision"):
            v531_cuda_profile("cuda:0")

    def test_identity_dilation_and_face_hull_exclude_white_collar(self):
        hair, skin, face, clothes = np.zeros((4, 18, 18), dtype=np.float32)
        face[5:8, 6:12] = .61
        hair[4, 6:12] = .51
        clothes[8:11, 6:12] = .60
        face[8:11, 6:12] = .40
        dwpose = {"faces": np.array([[(6 / 17, 5 / 17), (11 / 17, 5 / 17),
                                    (11 / 17, 10 / 17), (6 / 17, 10 / 17)]])}
        keep = strict_identity_keepout(hair, skin, face, clothes, dwpose, 12, 8)
        self.assertTrue(keep[5:8, 6:12].all())
        self.assertTrue(keep[4, 6:12].all())
        self.assertTrue(keep[6, 5])
        self.assertFalse(keep[8:11, 6:12].any())

    def test_upper_throat_preserves_only_bare_skin_above_threshold(self):
        hair, skin, face, clothes = np.zeros((4, 12, 12), dtype=np.float32)
        skin[2:10, 5:8] = .80
        clothes[2:10, 7] = .23
        keep = strict_identity_keepout(hair, skin, face, clothes, {}, 8, 5)
        self.assertTrue(keep[6, 5])
        self.assertFalse(keep[7, 5])
        self.assertFalse(keep[6, 7])

    def test_matte_fully_replaces_low_contrast_old_clothes_and_protects_keepout(self):
        old = np.full((24, 24, 3), (45, 52, 48), dtype=np.uint8)
        new = np.full_like(old, (40, 44, 42))
        old_parse = np.zeros((6, 24, 24), dtype=np.float32)
        new_parse = old_parse.copy()
        old_parse[4, 12, 10] = .26
        new_parse[4, 18, 16] = .26
        erased = np.zeros((24, 24), dtype=bool)
        erased[7:20, 5:19] = True
        excluded = np.zeros_like(erased)
        excluded[12, 10] = True
        alpha = agnostic_edit_matte(old, new, old_parse, new_parse, erased, excluded)
        self.assertEqual(float(alpha[12, 12]), 1.)
        self.assertEqual(float(alpha[18, 16]), 1.)
        self.assertEqual(float(alpha[12, 10]), 0.)
        self.assertGreater(float(alpha[12, 17]), 0.)
        self.assertLess(float(alpha[12, 17]), 1.)
        self.assertFalse(alpha[~erased].any())

    def test_boundary_color_matching_removes_large_seam_and_preserves_person(self):
        old_rgb = np.full((80, 80, 3), 130, np.uint8)
        new_rgb = old_rgb.copy()
        old_parse = np.zeros((6, 80, 80), dtype=np.float32)
        old_parse[0] = 1.
        new_parse = old_parse.copy()
        new_parse[4, 40, 40] = .9
        new_parse[2, 40, 41] = .9
        erased = np.zeros((80, 80), bool)
        erased[18:62, 18:62] = True
        new_rgb[erased] = 60
        excluded = np.zeros_like(erased)
        excluded[26, 34] = True
        alpha, rgb = agnostic_edit_matte(old_rgb, new_rgb, old_parse, new_parse, erased, excluded, return_rgb=True)
        self.assertTrue(np.allclose(rgb[38, 40], 130.))
        self.assertTrue(np.allclose(rgb[20, 38:43], 130.))
        self.assertTrue(np.all(rgb[40, 40:42] == 60))
        self.assertTrue(np.all(alpha[40, 40:42] == 1))
        self.assertEqual(alpha[26, 34], 0.)
        self.assertTrue(np.all(rgb[26, 34] == 60))
        self.assertTrue(np.all(rgb[~erased] == 130))

    def test_harmonic_correction_skips_disconnected_background_without_an_anchor(self):
        old = np.full((26, 52, 3), 176, np.uint8)
        new = np.full_like(old, 102)
        background = np.zeros(old.shape[:2], dtype=bool)
        background[5:20, 6:15] = True
        background[5:20, 35:46] = True
        reference = np.zeros_like(background)
        reference[5:20, 5] = True
        corrected = harmonic_background(old, new, background, reference)
        self.assertTrue(np.allclose(corrected[5:20, 6:15], 176))
        self.assertTrue(np.array_equal(corrected[:, 35:], new[:, 35:]))
        self.assertTrue(np.array_equal(corrected[~background], new[~background]))

    @patch("training.agnostic_v52.load_mask_ops")
    def test_clipped_hip_does_not_shorten_erase_and_top_background_survives(self, load_ops):
        ops = load_ops.return_value
        ops.dilate_mask.side_effect = lambda mask, **_: mask
        ops.create_contour_following_mask.side_effect = lambda mask, **_: mask
        ops.asymmetric_dilate_mask.side_effect = lambda mask, **_: mask

        def bounded(mask):
            result = np.zeros_like(mask)
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            result[y:y + h, x:x + w] = True
            return result

        ops.create_bounded_mask.side_effect = bounded
        rgb = np.full((100, 100, 3), 200, np.uint8)
        parse = np.zeros((6, 100, 100), dtype=np.float32)
        parse[0, :20] = 1
        parse[4, 20:, 24:76] = .9
        parse[0, :35, 51:72] = 1
        parse[4, :35, 51:72] = 0
        pose = np.zeros((33, 4), dtype=np.float32)
        pose[11] = (.25, .32, 0, .95)
        pose[12] = (.75, .32, 0, .95)
        pose[23] = (.28, .60, 0, .95)
        pose[24] = (.72, .60, 0, .95)
        _, mask, _, exclusion = apache2_clothing_agnostic_v53(rgb, parse, {}, pose, source="unused")
        self.assertTrue(exclusion[24, 61])
        self.assertFalse(mask[24, 61])
        self.assertTrue(mask[99, 45])

    def test_roi_tightens_in_bounds_and_contains_visible_wrist(self):
        parse = np.zeros((6, 720, 1280), dtype=np.float32)
        parse[4, 150:540, 390:865] = .8
        pose = np.zeros((33, 4), dtype=np.float32)
        pose[11] = (.5, .375, 0, .9)
        pose[12] = (.375, .375, 0, .9)
        pose[15] = (.75, .5, 0, .8)
        pose[16] = (.99, .99, 0, .1)
        self.assertEqual(visible_roi_v53(parse, pose, 1280, 720), (374, 134, 976, 562))
        self.assertEqual(visible_roi_v53(np.zeros_like(parse), None, 1280, 720), (0, 0, 1280, 720))


if __name__ == "__main__":
    unittest.main()
