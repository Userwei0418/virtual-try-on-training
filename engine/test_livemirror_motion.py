"""Regression tests for motion composition, with no GPU or private camera input."""
import unittest

import cv2
import numpy as np

from engine.livemirror_engine import (
    Keyframe, LiveMirror, blend_keyframes, extend_garment_edge, limbs_moved, outside_person, small_gray,
)


class LiveMirrorMotionTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.zeros((33, 4), dtype=np.float32)
        self.pose[11] = (.35, .35, 0., .99)
        self.pose[12] = (.65, .35, 0., .99)
        self.pose[13] = (.29, .59, 0., .90)
        self.pose[15] = (.31, .81, 0., .90)
        alpha = np.zeros((320, 576), dtype=np.float32)
        alpha[115:300, 165:408] = 1.
        shirt = np.repeat(.06 * alpha[..., None], 3, axis=2)
        shirt[159:177, 260:290] = (1., .33, .02)
        rgb = np.random.default_rng(9).integers(0, 255, (320, 576, 3), dtype=np.uint8)
        self.keyframe = Keyframe(small_gray(rgb), shirt, alpha, 1, 0., 0., points_k=self.pose)

    def test_lift_preserves_single_print_with_offscreen_hips(self):
        live = self.pose.copy()
        live[:, :2] += (30 / 576, -75 / 320)
        mirror = LiveMirror(None, 0)
        layer, (left, top, _, _) = mirror.warp(self.keyframe, self.keyframe.gray, 576, 320, live)
        y, x = np.where(layer[..., 0] > .9)
        self.assertEqual((x.min() + left, x.max() + left, y.min() + top, y.max() + top), (290, 319, 84, 101))

    def test_small_residual_uses_float32_remap(self):
        gray = cv2.warpAffine(self.keyframe.gray, np.float32([[1, 0, 2], [0, 1, 2]]), (320, 180))
        mirror = LiveMirror(None, 0)
        layer, _ = mirror.warp(self.keyframe, gray, 576, 320, self.pose)
        self.assertEqual(layer.dtype, np.float32)
        self.assertGreater(layer[..., 3].max(), .99)

    def test_fade_chooses_one_print_when_generators_disagree(self):
        first = self.keyframe.premultiplied_rgba
        second = first.copy()
        second[159:177, 260:290, :3] = (.06, .06, .06)
        second[206:224, 260:290, :3] = (1., .33, .02)
        for fraction in (.2, .4, .6, .8, 1.):
            with self.subTest(fraction=fraction):
                layer = blend_keyframes(first, second, fraction)
                orange = (layer[..., 0] > .3) & (layer[..., 0] > 2 * layer[..., 1])
                self.assertEqual(cv2.connectedComponents(orange.astype(np.uint8))[0], 2)

    def test_outer_mask_leaves_enclosed_parse_holes_opaque(self):
        parse = np.ones((6, 54, 96), dtype=np.float32)
        parse[0, 8:50, 20:78] = 0.
        parse[0, 22:27, 45:52] = 1.
        outside = outside_person(parse)
        self.assertLess(outside[24, 48], .01)
        self.assertGreater(outside[5, 8], .99)

    def test_feather_samples_garment_instead_of_original_sweater(self):
        rgb = np.full((20, 20, 3), 234, dtype=np.uint8)
        rgb[6:15, 6:15] = 17
        alpha = np.zeros((20, 20), dtype=np.float32)
        alpha[5:16, 5:16] = .4
        alpha[6:15, 6:15] = 1.
        parse = np.zeros((6, 20, 20), dtype=np.float32)
        parse[4] = 1.
        extended = extend_garment_edge(rgb, alpha, parse)
        np.testing.assert_array_equal(extended[10, 5], (17, 17, 17))
        np.testing.assert_array_equal(extended[0, 0], (234, 234, 234))

    def test_wrist_movement_refreshes_without_shoulder_motion(self):
        live = self.pose.copy()
        live[15, 1] -= .06
        self.assertTrue(limbs_moved(self.pose, live, (576, 320)))
        self.assertFalse(limbs_moved(self.pose, self.pose, (576, 320)))

    def test_remote_429_skips_local_m5_fallback(self):
        from io import BytesIO
        from unittest.mock import patch
        from urllib.error import HTTPError
        from engine.livemirror_engine import KeyframeRenderer, RemoteWorkerBusy

        renderer = KeyframeRenderer("/tmp/missing-base", "/tmp/missing-lora.safetensors", None,
                                    "/tmp/missing-garment.png", remote_url="http://127.0.0.1:8780/keyframe")
        busy = HTTPError(renderer.remote_url, 429, "Busy", hdrs=None, fp=BytesIO(b"busy"))
        with patch.object(renderer, "sample_remote", side_effect=busy), \
             patch.object(renderer, "prepare", side_effect=AssertionError("Must not load local M5 on HTTP 429")):
            with self.assertRaises(RemoteWorkerBusy):
                renderer.sample(np.zeros((64, 64, 3), dtype=np.uint8), 7)
        self.assertEqual(renderer.remote_retry_at, 0.)
