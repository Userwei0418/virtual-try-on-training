"""Supply a pose crop from vetted MediaPipe landmarks on a single-person ROI."""

from importlib import import_module

import numpy as np


def upper_body_box(points, width, height):
    if points is None or points.shape != (33, 4):
        return None
    visible = (points[:, 3] >= .55) & np.isfinite(points[:, :2]).all(axis=1)
    visible &= ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all(axis=1)
    if not visible[11:13].all() or not visible[13:15].any():
        return None
    pixels = points[:, :2] * (width, height)
    shoulders = pixels[11:13]
    span = float(np.linalg.norm(shoulders[0] - shoulders[1]))
    if span < 24:
        return None
    anchors = pixels[:25][visible[:25]]
    minimum = anchors.min(axis=0) - np.array((.22, .34)) * span
    maximum = anchors.max(axis=0) + np.array((.22, .23)) * span
    maximum[1] = max(maximum[1], shoulders[:, 1].mean() + 1.45 * span)
    minimum = np.maximum(minimum, (0, 0))
    maximum = np.minimum(maximum, (width, height))
    return np.concatenate((minimum, maximum))[None]


class ROIPose:
    """Keep upstream output decoding and use YOLO when the ROI pose disagrees."""

    def __init__(self, detector):
        self.detector = detector
        self.prior = detector.pose_estimation
        upstream = import_module(type(self.prior).__module__)
        self.inference_pose = upstream.inference_pose
        detector.pose_estimation = self._estimate
        self.box = None
        self.hits = self.fallbacks = 0

    def __call__(self, image):
        return self.detector(image)

    def _estimate(self, image):
        if self.box is None:
            return self.prior(image)
        xy, score = self.inference_pose(self.prior.session_pose, self.box, image)
        source = np.concatenate((xy, score[..., None]), axis=-1)
        neck = source[:, [5, 6]].mean(axis=1)
        neck[:, 2] = (score[:, [5, 6]] > .3).all(axis=1)
        source = np.insert(source, 17, neck, axis=1)
        # The pinned decoder expects the OpenPose order from Wholebody.
        source[:, [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]] = source[:,
            [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]]
        return source[..., :2], source[..., 2]

    def from_landmarks(self, image, points):
        height, width = image.shape[:2]
        self.box = upper_body_box(points, width, height)
        if self.box is not None:
            try:
                result = self.detector(image)
            finally:
                self.box = None
            body = result["bodies"]
            subset = np.asarray(body["subset"])
            candidates = np.asarray(body["candidate"])
            indexes = subset[0, [5, 2]].astype(int) if len(subset) else np.array([-1, -1])
            if ((indexes >= 0) & (indexes < len(candidates))).all():
                detected = candidates[indexes, :2] * (width, height)
                anchors = points[11:13, :2] * (width, height)
                span = np.linalg.norm(anchors[0]-anchors[1])
                if np.isfinite(detected).all() and np.linalg.norm(detected-anchors, axis=1).max() <= .32*span:
                    self.hits += 1
                    return result
        self.fallbacks += 1
        return self.detector(image)
