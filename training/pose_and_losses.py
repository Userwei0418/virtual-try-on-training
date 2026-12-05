"""Shared skeletal conditioning, analytical garment alignment, and training losses."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _segment_distance_map(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    sigma: float,
) -> np.ndarray:
    """Gaussian distance map to line segment p0 -> p1 in normalized [0, 1] image coordinates."""
    vx = p1[0] - p0[0]
    vy = p1[1] - p0[1]
    denom = vx * vx + vy * vy + 1e-8
    t = np.clip(((grid_x - p0[0]) * vx + (grid_y - p0[1]) * vy) / denom, 0.0, 1.0)
    proj_x = p0[0] + t * vx
    proj_y = p0[1] + t * vy
    dist2 = (grid_x - proj_x) ** 2 + (grid_y - proj_y) ** 2
    return np.exp(-dist2 / (2.0 * sigma * sigma)).astype(np.float32)


def _quad_mask(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    pts: list[tuple[float, float]],
    feather: float = 0.025,
) -> np.ndarray:
    """Soft signed-distance interior mask for a convex/quasi-convex torso quad (LS, RS, RH, LH)."""
    poly = np.asarray(pts, dtype=np.float32)
    cx, cy = poly.mean(axis=0)
    # Ensure consistent winding around centroid
    angles = np.arctan2(poly[:, 1] - cy, poly[:, 0] - cx)
    poly = poly[np.argsort(angles)]

    inside = np.ones(np.broadcast_shapes(grid_x.shape, grid_y.shape), dtype=np.float32)
    for i in range(4):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % 4]
        ex, ey = x1 - x0, y1 - y0
        elen = np.hypot(ex, ey) + 1e-6
        # Inward normal pointing toward centroid
        nx, ny = -ey / elen, ex / elen
        if (cx - x0) * nx + (cy - y0) * ny < 0:
            nx, ny = -nx, -ny
        signed_d = (grid_x - x0) * nx + (grid_y - y0) * ny
        edge_soft = 1.0 / (1.0 + np.exp(-signed_d / max(feather, 1e-4)))
        inside *= edge_soft
    return inside


@lru_cache(maxsize=8)
def coordinate_grid(height, width):
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    return xs, ys


def rasterize_pose_9ch(
    landmarks_33: np.ndarray,
    height: int = 576,
    width: int = 384,
) -> np.ndarray:
    """Convert MediaPipe 33 normalized landmarks [33, 4] (x, y, z, visibility) into [9, H, W] float32 map.

    Channels:
      0: Soft torso quad (shoulders 11, 12 to hips 23, 24)
      1: Neck-to-head centerline & nose/ear anchor (0, 11-12 midpoint)
      2: Left upper arm (11 -> 13) weighted by visibility
      3: Right upper arm (12 -> 14) weighted by visibility
      4: Left forearm + hand (13 -> 15 -> 19) weighted by visibility
      5: Right forearm + hand (14 -> 16 -> 20) weighted by visibility
      6: Hip/waist line (23 -> 24)
      7: Signed torso yaw scalar field ((z_12 - z_11) / shoulder_span in [-1, 1] gated on torso)
      8: Foreground occluding arm depth map (positive when arm z is closer to camera than torso z)
    """
    grid_x, grid_y = coordinate_grid(height, width)
    out = np.zeros((9, height, width), dtype=np.float32)

    if landmarks_33 is None or len(landmarks_33) < 25:
        return out

    pts = np.asarray(landmarks_33, dtype=np.float32)
    ls, rs = pts[11], pts[12]
    lh, rh = pts[23], pts[24]
    span = float(np.hypot(rs[0] - ls[0], rs[1] - ls[1]))
    if span < 0.04:
        return out

    _, hips, center, _, _, _, _ = pose_geometry_torch(torch.from_numpy(pts[None]), height, width)
    s_mid = center[0].numpy()
    lh_xy, rh_xy = hips[0].numpy()

    # Ch 0: Soft torso quad
    out[0] = _quad_mask(
        grid_x,
        grid_y,
        [(float(ls[0]), float(ls[1])), (float(rs[0]), float(rs[1])), rh_xy, lh_xy],
        feather=max(0.018, span * 0.08),
    )

    # Ch 1: Neck & head axis
    nose = pts[0]
    out[1] = _segment_distance_map(
        grid_x, grid_y, (float(nose[0]), float(nose[1])), (float(s_mid[0]), float(s_mid[1])), sigma=span * 0.16
    )

    # Ch 2 & 3: Upper arms
    le, re = pts[13], pts[14]
    out[2] = _segment_distance_map(
        grid_x, grid_y, (float(ls[0]), float(ls[1])), (float(le[0]), float(le[1])), sigma=span * 0.12
    ) * float(np.clip(min(ls[3], le[3]), 0.0, 1.0))
    out[3] = _segment_distance_map(
        grid_x, grid_y, (float(rs[0]), float(rs[1])), (float(re[0]), float(re[1])), sigma=span * 0.12
    ) * float(np.clip(min(rs[3], re[3]), 0.0, 1.0))

    # Ch 4 & 5: Forearms + hands
    lw, rw = pts[15], pts[16]
    li = pts[19] if pts[19, 3] > 0.4 else lw
    ri = pts[20] if pts[20, 3] > 0.4 else rw
    l_fore = np.maximum(
        _segment_distance_map(grid_x, grid_y, (float(le[0]), float(le[1])), (float(lw[0]), float(lw[1])), sigma=span * 0.105),
        _segment_distance_map(grid_x, grid_y, (float(lw[0]), float(lw[1])), (float(li[0]), float(li[1])), sigma=span * 0.095),
    )
    r_fore = np.maximum(
        _segment_distance_map(grid_x, grid_y, (float(re[0]), float(re[1])), (float(rw[0]), float(rw[1])), sigma=span * 0.105),
        _segment_distance_map(grid_x, grid_y, (float(rw[0]), float(rw[1])), (float(ri[0]), float(ri[1])), sigma=span * 0.095),
    )
    out[4] = l_fore * float(np.clip(min(le[3], lw[3]), 0.0, 1.0))
    out[5] = r_fore * float(np.clip(min(re[3], rw[3]), 0.0, 1.0))

    # Ch 6: Hip / hem anchor line
    out[6] = _segment_distance_map(grid_x, grid_y, lh_xy, rh_xy, sigma=span * 0.11)

    # Ch 7: Signed torso yaw map in [-1, 1]
    yaw = float(np.clip((rs[2] - ls[2]) / max(span, 1e-4), -1.0, 1.0))
    out[7] = out[0] * yaw

    # Ch 8: Continuous foreground arm depth advantage (closer to camera => negative z in MediaPipe)
    torso_z = 0.5 * float(ls[2] + rs[2])
    l_near = float(np.clip((torso_z - 0.5 * (le[2] + li[2])) / max(span, 1e-4), 0.0, 1.5) / 1.5)
    r_near = float(np.clip((torso_z - 0.5 * (re[2] + ri[2])) / max(span, 1e-4), 0.0, 1.5) / 1.5)
    out[8] = np.clip(np.maximum(out[4] * l_near + 0.5 * out[2] * l_near, out[5] * r_near + 0.5 * out[3] * r_near), 0.0, 1.0)
    return out


@lru_cache(maxsize=24)
def pixel_centers(height, width, device, dtype=torch.float32):
    with torch.inference_mode(False):
        x = (torch.arange(width, device=device, dtype=torch.float32) + .5) / width
        y = (torch.arange(height, device=device, dtype=torch.float32) + .5) / height
        return x.to(dtype)[None, None, None, :], y.to(dtype)[None, None, :, None]


def pose_geometry_torch(points, height, width):
    """Return torso anchors, orientation and span in aspect-correct image units."""
    aspect = points.new_tensor((1., height / width))
    xy = points[..., :2] * aspect
    shoulders, hips = xy[:, 11:13], xy[:, 23:25]
    center = shoulders.mean(1)
    shoulder_axis = shoulders[:, 0] - shoulders[:, 1]
    span = shoulder_axis.square().sum(-1).clamp_min(1e-8).sqrt()
    right = shoulder_axis / span[:, None]
    down = torch.stack((-right[:, 1], right[:, 0]), -1)
    face_alignment = (down * (center - xy[:, 0])).sum(-1)
    flip = torch.where(points[:, 0, 3] > .2, face_alignment < 0, down[:, 1] < 0)
    down = torch.where(flip[:, None], -down, down)
    low = center + down * (.985 * span[:, None])
    side = right * (.39 * span[:, None])
    estimate = torch.stack((low + side, low - side), 1)
    reliability = ((points[:, 23:25, 3].amin(1) - .25) / .35).clamp(0, 1)
    in_frame = (points[:, 23:25, 1].amax(1) <= .98)
    anatomically_below = (((hips - center[:, None]) * down[:, None]).sum(-1).amin(1) > .20 * span)
    blend = (reliability * in_frame * anatomically_below)[:, None, None]
    hips = torch.lerp(estimate, hips, blend)
    yaw = ((points[:, 12, 2] - points[:, 11, 2]) / span).clamp(-1, 1)
    return shoulders / aspect, hips / aspect, center / aspect, right, down, span, yaw


def _face_keepout(points, x, y, center, right, down, span, height, width, v30=False):
    aspect = points.new_tensor((1., height / width))
    face = (points[:, :11, :2] - center[:, None]) * aspect
    valid = points[:, :11, 3] > (.25 if v30 else .2)
    if v30:
        valid = valid & ((points[:, :11, :2] >= 0) & (points[:, :11, :2] <= 1)).all(-1)
    # A conservative head box is still defined if all face points are unavailable.
    horiz = (face * right[:, None]).sum(-1)
    vert = (face * down[:, None]).sum(-1)
    positive_inf, negative_inf = torch.inf, -torch.inf
    vis = valid.any(1)
    rl = torch.where(vis, horiz.masked_fill(~valid, positive_inf).amin(1), -.21 * span)
    rr = torch.where(vis, horiz.masked_fill(~valid, negative_inf).amax(1), .21 * span)
    vt = torch.where(vis, vert.masked_fill(~valid, positive_inf).amin(1), -.57 * span)
    vb = torch.where(vis, vert.masked_fill(~valid, negative_inf).amax(1), -.22 * span)
    x = x - center[:, None, None, 0:1]
    y = (y - center[:, None, None, 1:2]) * aspect[1]
    hx = x * right[:, 0, None, None, None] + y * right[:, 1, None, None, None]
    hy = x * down[:, 0, None, None, None] + y * down[:, 1, None, None, None]
    left, right_edge = rl - .24 * span, rr + .24 * span
    top, bottom = vt - .28 * span, torch.minimum(vb + .28 * span, (-.14 if v30 else -.13) * span)
    pad = (.035 * span).clamp_min(1 / height)[:, None, None, None]
    horizontal = torch.minimum(hx - left[:, None, None, None], right_edge[:, None, None, None] - hx)
    vertical = torch.minimum(hy - top[:, None, None, None], bottom[:, None, None, None] - hy)
    return (torch.minimum(horizontal, vertical) / pad).clamp(0, 1)


def rasterize_pose_10ch_torch(points, height=576, width=384, geometry=None, v30=False):
    """Batched MediaPipe conditioning on the same device and pixel grid as the model."""
    if geometry is None:
        geometry = pose_geometry_torch(points, height, width)
    shoulders, hips, center, right, down, span, yaw = geometry
    x, y = pixel_centers(height, width, points.device, points.dtype)
    aspect = height / width
    ls, rs = shoulders.unbind(1)
    lh, rh = hips.unbind(1)
    left_elbow, right_elbow, left_wrist, right_wrist = points[:, 13:17, :2].unbind(1)
    left_hand = torch.where((points[:, 19, 3] > .4)[:, None], points[:, 19, :2], left_wrist)
    right_hand = torch.where((points[:, 20, 3] > .4)[:, None], points[:, 20, :2], right_wrist)
    head_anchor = points[:, 0, :2]
    if v30:
        fallback = center - .42 * span[:, None] * down / points.new_tensor((1., aspect))
        head_anchor = torch.where(visible_landmarks_v30(points)[:, :1], head_anchor, fallback)
    a = torch.stack((head_anchor, ls, rs, left_elbow, right_elbow, left_wrist, right_wrist, lh), 1)
    b = torch.stack((center, left_elbow, right_elbow, left_wrist, right_wrist, left_hand, right_hand, rh), 1)
    u, v = (b - a).unbind(-1)
    v = v * aspect
    gx, gy = x - a[..., 0, None, None], (y - a[..., 1, None, None]) * aspect
    u, v = u[..., None, None], v[..., None, None]
    t = ((gx * u + gy * v) / (u.square() + v.square()).clamp_min(1e-8)).clamp(0, 1)
    d2 = (gx - t * u).square() + (gy - t * v).square()
    widths = points.new_tensor((.16, .12, .12, .105, .105, .095, .095, .11))
    sigma = (span[:, None] * widths).clamp_min(1e-4)
    line = torch.exp(d2 * (-.5 / sigma.square())[..., None, None])
    visibility = points[..., 3].clamp(0, 1)
    la = line[:, 1] * visibility[:, 11].minimum(visibility[:, 13])[:, None, None]
    ra = line[:, 2] * visibility[:, 12].minimum(visibility[:, 14])[:, None, None]
    lf = line[:, 3].maximum(line[:, 5]) * visibility[:, 13].minimum(visibility[:, 15])[:, None, None]
    rf = line[:, 4].maximum(line[:, 6]) * visibility[:, 14].minimum(visibility[:, 16])[:, None, None]
    poly = torch.stack((rs, ls, lh, rh), 1)
    nxt = torch.cat((poly[:, 1:], poly[:, :1]), 1)
    ex, ey = (nxt - poly).unbind(-1)
    ey = ey * aspect
    nx, ny = -ey, ex
    mid = poly.mean(1)
    sign = torch.where((mid[:, None, 0] - poly[..., 0]) * nx
                       + (mid[:, None, 1] - poly[..., 1]) * aspect * ny < 0, -1., 1.)
    normalizer = sign / (ex.square() + ey.square()).clamp_min(1e-8).sqrt()
    sx = (x - poly[..., 0, None, None]) * (nx * normalizer)[..., None, None]
    sy = (y - poly[..., 1, None, None]) * (ny * normalizer * aspect)[..., None, None]
    torso = torch.sigmoid((sx + sy) / (.08 * span).clamp_min(.018)[:, None, None, None]).prod(1)
    depth = points[..., 2]
    shoulder_depth = depth[:, 11:13].mean(1)
    lnear = ((shoulder_depth - (depth[:, 13] + depth[:, 19]) * .5) / (1.5 * span)).clamp(0, 1)
    rnear = ((shoulder_depth - (depth[:, 14] + depth[:, 20]) * .5) / (1.5 * span)).clamp(0, 1)
    occluder = ((lf + .5 * la) * lnear[:, None, None]).maximum((rf + .5 * ra) * rnear[:, None, None])
    head = _face_keepout(points, x, y, center, right, down, span, height, width, v30)[:, 0]
    return torch.stack((torso, line[:, 0], la, ra, lf, rf, line[:, 7], torso * yaw[:, None, None],
                        occluder.clamp(0, 1), head), 1)


def compute_uv_prior_torch(points, garment_anchors, height=576, width=384, geometry=None):
    """Analytical batched affine least squares mapping output pixel centers to garment UV."""
    if geometry is None:
        geometry = pose_geometry_torch(points, height, width)
    shoulders, hips, center, right, _, span, yaw = geometry
    aspect = points.new_tensor((1., height / width))
    seam = center[:, None] + 1.04 * (shoulders - center[:, None])
    corners = torch.cat((seam.flip(1), hips.flip(1)), 1)
    corners = corners + (.06 * yaw * span)[:, None, None] * right[:, None] / aspect
    origin = corners.mean(1)
    offsets = corners - origin[:, None]
    garment_anchors = garment_anchors.reshape(-1, 4, 2).to(points)
    uv_center = garment_anchors.mean(1)
    uv_offsets = garment_anchors - uv_center[:, None]
    ox, oy = offsets.unbind(-1)
    cxx, cyy = ox.square().sum(1) + 1e-6, oy.square().sum(1) + 1e-6
    cxy = (ox * oy).sum(1)
    px = (ox[..., None] * uv_offsets).sum(1)
    py = (oy[..., None] * uv_offsets).sum(1)
    det = (cxx * cyy - cxy.square()).clamp_min(1e-12)
    ax = (cyy[:, None] * px - cxy[:, None] * py) / det[:, None]
    ay = (cxx[:, None] * py - cxy[:, None] * px) / det[:, None]
    x, y = pixel_centers(height, width, points.device, points.dtype)
    u = (x - origin[:, 0, None, None, None]) * ax[..., None, None]
    v = (y - origin[:, 1, None, None, None]) * ay[..., None, None]
    return ((u + v + uv_center[..., None, None]) * 2 - 1).permute(0, 2, 3, 1)


def camera_conditions(points, anchors, height, width):
    """Use one geometry solve for both the dense pose maps and the affine prior."""
    geometry = pose_geometry_torch(points, height, width)
    return (rasterize_pose_10ch_torch(points, height, width, geometry),
            compute_uv_prior_torch(points, anchors, height, width, geometry))


UV_PRIOR_V30 = (.64, .60, -.03, 1., .08)


def visible_landmarks_v30(points):
    xy = points[..., :2]
    return (points[..., 3] >= .25) & ((xy >= 0) & (xy <= 1)).all(-1)


def pose_geometry_v30(points, height, width):
    """Orient the torso in square pixels while excluding cropped landmarks."""
    aspect = points.new_tensor((1., height / width))
    xy = points[..., :2] * aspect
    shoulders, hips = xy[:, 11:13], xy[:, 23:25]
    center = shoulders.mean(1)
    shoulder_axis = shoulders[:, 0] - shoulders[:, 1]
    span = shoulder_axis.square().sum(-1).clamp_min(1e-8).sqrt()
    right = shoulder_axis / span[:, None]
    down = torch.stack((-right[:, 1], right[:, 0]), -1)
    visible = visible_landmarks_v30(points)
    face_visibility = visible[:, 1:11]
    face_mean = (xy[:, 1:11] * face_visibility[..., None]).sum(1)
    face_mean = face_mean / face_visibility.sum(1, keepdim=True).clamp_min(1)
    face = torch.where(visible[:, 0, None], xy[:, 0], face_mean)
    face_above = ((center - face) * down).sum(-1)
    orient_with_face = visible[:, :11].any(1) & (face_above.abs() > .06 * span)
    flip = torch.where(orient_with_face, face_above < 0, down[:, 1] < 0)
    down = torch.where(flip[:, None], -down, down)
    hip_projection = ((hips.mean(1) - center) * down).sum(-1) / span
    reliability = ((points[:, 23:25, 3].amin(1) - .25) / .35).clamp(0, 1)
    hip_edge = ((1 - points[:, 23:25, 1].amax(1)) / .14).clamp(0, 1)
    reliability *= visible[:, 23:25].all(1) * hip_edge * (hip_projection > .2)
    hip_depth = torch.lerp(torch.full_like(span, 1.02), hip_projection.clamp(.85, 1.20), reliability)
    hem = center + (hip_depth * span)[:, None] * down
    half_hi = .39 * span[:, None] * right
    raster_hips = torch.stack((hem + half_hi, hem - half_hi), 1)
    yaw = ((points[:, 12, 2] - points[:, 11, 2]) / span).clamp(-1, 1)
    return shoulders / aspect, raster_hips / aspect, center / aspect, right, down, span, yaw


def compute_uv_prior_v30(points, garment_anchors, height, width, geometry=None, coefficients=UV_PRIOR_V30):
    """Map a trapezoid based on outer cloth edges onto canonical garment UV."""
    if geometry is None:
        geometry = pose_geometry_v30(points, height, width)
    _, hips, center, right, down, span, yaw = geometry
    k_top, k_bot, k_ytop, k_ybot, k_yaw = coefficients
    aspect = height / width
    x, y = pixel_centers(height, width, points.device, points.dtype)
    x, y = x[:, 0] - center[:, 0, None, None], (y[:, 0] - center[:, 1, None, None]) * aspect
    across = x * right[:, 0, None, None] + y * right[:, 1, None, None]
    along = x * down[:, 0, None, None] + y * down[:, 1, None, None]
    bottom_depth = ((hips.mean(1) - center) * points.new_tensor((1., aspect)) * down).sum(-1)
    top_depth = k_ytop * span
    length = (k_ybot * bottom_depth - top_depth).clamp_min(.3 * span)
    v = (along - top_depth[:, None, None]) / length[:, None, None]
    width_factor = (1. - .22 * yaw.abs()).clamp(.72, 1.)
    half_width = (k_top + v.clamp(0, 1) * (k_bot - k_top)) * (span * width_factor)[:, None, None]
    # Ordering of image corners is left-to-right for both mirror conventions.
    across *= torch.where(right[:, 0] >= 0, 1., -1.)[:, None, None]
    chest_shift = k_yaw * yaw * span
    u = .5 + (across - chest_shift[:, None, None]) / (2 * half_width.clamp_min(1e-4))
    tl, tr, bl, br = garment_anchors.to(points).reshape(-1, 4, 2).unbind(1)
    upper = torch.lerp(tl[:, None, None], tr[:, None, None], u[..., None])
    lower = torch.lerp(bl[:, None, None], br[:, None, None], u[..., None])
    return 2 * torch.lerp(upper, lower, v[..., None]) - 1


def camera_conditions_v30(points, anchors, height, width, coefficients):
    geometry = pose_geometry_v30(points, height, width)
    return (rasterize_pose_10ch_torch(points, height, width, geometry, v30=True),
            compute_uv_prior_v30(points, anchors, height, width, geometry, coefficients))


def jacobian_folding_loss(grid):
    """Penalize orientation reversal after normalizing for pixel resolution."""
    _, h, w, _ = grid.shape
    grid = grid.float()
    center = grid[:, :-1, :-1]
    dx = (grid[:, :-1, 1:] - center) * (w / 2)
    dy = (grid[:, 1:, :-1] - center) * (h / 2)
    determinant = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    return F.relu(.01 - determinant).mean()


class GradientEdgeLoss(nn.Module):
    """Sharpness loss on spatial image gradients (prevents blurry collars, logos, and arm edges)."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight_map: torch.Tensor | None = None) -> torch.Tensor:
        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
        diff_x = (dx_p - dx_t).abs()
        diff_y = (dy_p - dy_t).abs()
        if weight_map is not None:
            diff_x = diff_x * weight_map[:, :, :, 1:]
            diff_y = diff_y * weight_map[:, :, 1:, :]
        return diff_x.mean() + diff_y.mean()


class MultiScalePatchDiscriminator(nn.Module):
    """Lightweight spectral-norm PatchGAN discriminator for crisp cotton knit texture."""

    def __init__(self, in_ch: int = 6, base_ch: int = 48):
        super().__init__()

        def block(ic: int, oc: int, stride: int = 2, norm: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [
                nn.utils.spectral_norm(nn.Conv2d(ic, oc, kernel_size=4, stride=stride, padding=1))
            ]
            if norm:
                layers.append(nn.GroupNorm(min(8, oc), oc))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.scale1 = nn.Sequential(
            *block(in_ch, base_ch, stride=2, norm=False),
            *block(base_ch, base_ch * 2, stride=2),
            *block(base_ch * 2, base_ch * 4, stride=2),
            *block(base_ch * 4, base_ch * 4, stride=1),
            nn.utils.spectral_norm(nn.Conv2d(base_ch * 4, 1, kernel_size=4, stride=1, padding=1)),
        )
        self.scale2 = nn.Sequential(
            *block(in_ch, base_ch, stride=2, norm=False),
            *block(base_ch, base_ch * 2, stride=2),
            *block(base_ch * 2, base_ch * 4, stride=1),
            nn.utils.spectral_norm(nn.Conv2d(base_ch * 4, 1, kernel_size=4, stride=1, padding=1)),
        )

    def forward(self, img_rgb: torch.Tensor, person_rgb: torch.Tensor) -> list[torch.Tensor]:
        x = torch.cat([img_rgb, person_rgb], dim=1)
        x_half = F.avg_pool2d(x, kernel_size=2, stride=2)
        return [self.scale1(x), self.scale2(x_half)]
