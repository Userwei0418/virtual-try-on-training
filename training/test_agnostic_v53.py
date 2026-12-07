import unittest

import numpy as np

from training.agnostic_v53 import agnostic_edit_matte, strict_identity_keepout, visible_roi_v53


class AgnosticV53Test(unittest.TestCase):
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
        old_parse[4, 12, 10] = .23
        new_parse[4, 18, 16] = .23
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
