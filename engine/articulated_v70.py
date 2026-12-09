"""Pose-weighted inverse sampling for a LiveMirror keyframe."""

from dataclasses import dataclass

import cv2
import numpy as np


BONES = ((11, 13), (12, 14), (13, 15), (14, 16))
GRID = 32


def segment_distance(x, y, a, b):
    dx, dy = b - a
    u = np.clip(((x - a[0]) * dx + (y - a[1]) * dy) / max(float(dx*dx + dy*dy), 1.), 0., 1.)
    return (x - a[0] - u*dx)**2 + (y - a[1] - u*dy)**2


def control_axes(bounds):
    left, top, right, bottom = bounds
    steps = (np.arange(GRID, dtype=np.float32) + .5) / GRID
    return np.meshgrid(left + steps*(right-left) - .5, top + steps*(bottom-top) - .5)


def limits(x, y, box):
    return (x - box[0] + .5) * GRID / (box[2] - box[0]) - .5, (y - box[1] + .5) * GRID / (box[3] - box[1]) - .5


def visible(points, a, b):
    return min(points[a, 3], points[b, 3]) >= .35 and ((points[[a,b], :2] >= 0) & (points[[a,b], :2] <= 1)).all()


@dataclass(slots=True)
class SleeveGrid:
    support: tuple
    weights: tuple
    bone_bounds: tuple
    anchors: np.ndarray
    span: float

    @classmethod
    def from_keyframe(cls, bounds, points, size, cloth_mask, sleeve, *, cloth_origin=(0, 0)):
        x, y = control_axes(bounds)
        scale = np.float32(size)
        xy = points[:, :2] * scale
        span = np.linalg.norm(xy[11] - xy[12])
        if span < 20 or bounds[0] >= bounds[2] or bounds[1] >= bounds[3] or sleeve == "sleeveless":
            return None
        cloth = cv2.remap(cloth_mask.astype(np.float32), x-cloth_origin[0], y-cloth_origin[1], cv2.INTER_LINEAR)
        middle = xy[11:13].mean(0)
        # The chest owns its print. Use the shoulder axis, also on side poses.
        axis = (xy[11] - xy[12]) / span
        if visible(points, 23, 24) and xy[23:25, 1].mean() - middle[1] > .35 * span:
            hips = xy[23:25].mean(0)
        else:
            hips = middle + np.float32((0, span))
        v = np.clip((y-middle[1])/max(float(hips[1]-middle[1]),1.), 0., 1.)
        trunk_x = middle[0] + v*(hips[0]-middle[0])
        axis_x = (x-trunk_x)*axis[0] + (y-middle[1])*axis[1]
        fields, boxes = [], []
        for index, (a, b) in enumerate(BONES):
            field = None
            box = None
            if (index < 2 or sleeve == "long_sleeve") and visible(points, a, b):
                start = xy[a]
                stop = xy[b]
                if sleeve == "short_sleeve":
                    stop = start + .68*(stop-start)
                sign = 1 if index % 2 == 0 else -1
                outside = np.clip((sign*axis_x - .38*span) / (.20*span), 0., 1.)
                sigma = .20*span if index < 2 else .14*span
                proximity = np.exp(-.5 * segment_distance(x, y, start, stop) / (sigma*sigma))
                field = (cloth * outside * proximity).astype(np.float32)
                yy, xx = np.nonzero(field > .10)
                if xx.size:
                    box = np.float32([[x[yy,xx].min(),y[yy,xx].min()],[x[yy,xx].max(),y[yy,xx].max()]])
                else:
                    field = None
            fields.append(field)
            boxes.append(box)
        if not any(field is not None for field in fields):
            return None
        # Treat the torso as the remaining weight to avoid doubling coverage at joints.
        total = sum(field for field in fields if field is not None)
        weights = tuple(field / np.maximum(total, 1.) if field is not None else None for field in fields)
        return cls(bounds, weights, tuple(boxes), xy, float(span))

    def transforms(self, reference, pose, size, torso):
        if pose is None or min(pose[11:13, 3]) < .35:
            return ()
        xy, target = reference[:, :2] * np.float32(size), pose[:, :2] * np.float32(size)
        predicted = xy[11:17] @ torso[:, :2].T + torso[:, 2]
        seen = (pose[11:17, 3] >= .35) & (reference[11:17, 3] >= .35)
        if np.max(np.sum((predicted[seen] - target[11:17][seen])**2, axis=1), initial=0.) <= 1.5**2:
            return ()
        result = []
        for index, (weight, (a, b)) in enumerate(zip(self.weights, BONES, strict=True)):
            if weight is None or not visible(pose, a, b):
                continue
            old, live = xy[b] - xy[a], target[b] - target[a]
            length = float(np.linalg.norm(old))
            live_length = float(np.linalg.norm(live))
            if min(length, live_length) < 8.:
                continue
            base = torso[:, :2] @ old
            angle = np.arctan2(base[0]*live[1] - base[1]*live[0], np.dot(base, live))
            angle = np.clip(angle, -2.05, 2.05)
            predicted = np.arctan2(base[1], base[0]) + angle
            delta = predicted - np.arctan2(old[1], old[0])
            c, s = np.cos(delta), np.sin(delta)
            linear = np.float32([[c,-s],[s,c]]) * np.float32(np.clip(live_length / length, .68, 1.50))
            transform = np.column_stack((linear, target[a] - linear @ xy[a]))
            confidence = np.clip((min(pose[a,3],pose[b,3])-.35)/.30, 0., 1.)
            result.append((index, transform, np.float32(confidence)))
        return result

    def inverse_grid(self, bounds, inverse, transforms):
        x, y = control_axes(bounds)
        bx = inverse[0,0]*x + inverse[0,1]*y + inverse[0,2]
        by = inverse[1,0]*x + inverse[1,1]*y + inverse[1,2]
        dx, dy, total = np.zeros_like(x), np.zeros_like(y), np.zeros_like(x)
        vacated = np.zeros_like(x)
        occupied = np.zeros_like(x)
        gx0, gy0 = limits(bx, by, self.support)
        center = self.anchors[11:13].mean(0)
        axis = (self.anchors[11] - self.anchors[12]) / self.span
        across_torso = np.abs((bx-center[0])*axis[0] + (by-center[1])*axis[1]) / self.span
        outside_torso = np.clip((across_torso - .48) / .10, 0., 1.)
        for index, transform, confidence in transforms:
            back = cv2.invertAffineTransform(transform)
            sx = back[0,0]*x + back[0,1]*y + back[0,2]
            sy = back[1,0]*x + back[1,1]*y + back[1,2]
            gx, gy = limits(sx, sy, self.support)
            weight = cv2.remap(self.weights[index], gx, gy, cv2.INTER_LINEAR) * confidence
            # Precisely covered sleeve pixels follow the bone. Restrict
            # blended margins to keep the mesh continuous at joints.
            weight = np.clip(weight * 1.4, 0., 1.)
            source_weight = cv2.remap(self.weights[index], gx0, gy0, cv2.INTER_LINEAR) * confidence
            departure = np.clip((source_weight - .035) * 6., 0., 1.)
            arrival = np.clip(weight * 4., 0., 1.)
            moved = np.clip((np.abs(sx-bx) + np.abs(sy-by) - 2.) / 14., 0., 1.)
            start,end = self.anchors[list(BONES[index])]
            # Clear vacated fabric beside the torso for both upper and lower arms.
            source_radius = ((.31 if index < 2 else .32)*self.span)**2
            source_corridor = np.clip(2.-2.*segment_distance(bx,by,start,end)/source_radius,0.,1.)
            live_start,live_end = np.stack((start,end)) @ transform[:,:2].T + transform[:,2]
            target_radius = (.20*self.span)**2 if index < 2 else source_radius
            target_corridor = np.clip(2.-2.*segment_distance(x,y,live_start,live_end)/target_radius,0.,1.)
            departure = np.maximum(departure,source_corridor * outside_torso * confidence)
            if index < 2:
                arrival *= 1. - outside_torso * (1. - target_corridor)
            arrival = np.maximum(arrival,target_corridor * confidence)
            np.maximum(vacated, departure * moved, out=vacated)
            np.maximum(occupied, arrival, out=occupied)
            dx += weight * (sx-bx)
            dy += weight * (sy-by)
            total += weight
        factor = np.maximum(total, 1.)
        retention = 1. - vacated * (1. - occupied)
        return np.stack((dx/factor, dy/factor, retention), axis=-1)

    def transformed_bounds(self, transforms):
        for index, transform, _ in transforms:
            (left, top), (right, bottom) = self.bone_bounds[index]
            points = np.float32([[left,top],[left,bottom],[right,top],[right,bottom]])
            yield points @ transform[:,:2].T + transform[:,2]
