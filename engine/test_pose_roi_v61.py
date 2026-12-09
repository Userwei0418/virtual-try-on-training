import unittest

import numpy as np

from engine.pose_roi_v61 import upper_body_box


class PoseRoiTests(unittest.TestCase):
    def test_box_keeps_arm_and_torso_when_head_and_hips_are_cropped(self):
        points = np.zeros((33, 4), dtype=np.float32)
        points[11] = (.72, .20, 0, .98)
        points[12] = (.26, .23, 0, .97)
        points[13] = (.91, .45, 0, .9)
        points[15] = (.99, .65, 0, .8)
        left, top, right, bottom = upper_body_box(points, 576, 320)[0]
        self.assertLess(left, .26 * 576)
        self.assertLess(top, .20 * 320)
        self.assertEqual(right, 576)
        self.assertEqual(bottom, 320)

    def test_unreliable_shoulder_falls_back_to_detection(self):
        points = np.zeros((33, 4), dtype=np.float32)
        points[11] = (.72, .20, 0, .98)
        points[12] = (.26, .23, 0, .40)
        points[13] = (.91, .45, 0, .9)
        self.assertIsNone(upper_body_box(points, 576, 320))
