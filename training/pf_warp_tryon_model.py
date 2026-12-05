"""PyTorch Reference Architecture for PF-WarpTryOn-Lite (v1.0).

Dual-Branch Parser-Free Real-Time Virtual Try-On Student Network:
  1. Multi-Scale Pyramidal Appearance Flow Estimator (FlowNet-Lite)
     Warps full-resolution RGBA flat-lay garment directly to preserve sharp chest prints/logos.
  2. Residual Erase-and-Shade Generator (TryOnResUNet)
     Erases original shirt collars/sleeves, inpaints exposed skin/neck, synthesizes 3D cloth shading,
     and predicts sub-pixel foreground arm occlusion & ROI alpha masks so face/hands/background
     remain 100% crisp and untouched.

Designed for:
  - Training: Colab H100 / A100 (BF16) distilled from FASHN VTON v1.5 Teacher pairs
  - Inference: Local Apple M5 MPS (FP16) at >= 30 FPS (384x576 crop -> composited into 720p stream)
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.pose_and_losses import camera_conditions


class DepthwiseSeparableResBlock(nn.Module):
    """Fast MPS/GPU-friendly residual block with BatchNorm + SiLU + Squeeze-Excite."""

    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        padding = dilation
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=3, padding=padding, dilation=dilation, groups=channels, bias=False
        )
        self.norm1 = nn.BatchNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        se_hidden = max(8, channels // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, se_hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(se_hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.norm1(self.dw(x)))
        out = self.norm2(self.pw2(self.act(self.pw1(out))))
        out = out * self.se(out)
        return residual + out


class DownStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_blocks: int = 2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[DepthwiseSeparableResBlock(out_ch) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.proj(x))


class UpStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, num_blocks: int = 2):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[DepthwiseSeparableResBlock(out_ch) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.blocks(self.fuse(torch.cat([x_up, skip], dim=1)))


@lru_cache(maxsize=32)
def make_base_grid(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # align_corners=False uses pixel centers, including at the two boundaries.
    # The immutable cache also serves training after an inference-only warmup.
    with torch.inference_mode(False):
        ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * (2 / height) - 1
        xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * (2 / width) - 1
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).to(dtype)


def warp_with_flow(tensor: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp [B, C, H, W] tensor with normalized offset flow [B, 2, H, W] in [-2, 2]."""
    _, _, h, w = tensor.shape
    base_grid = make_base_grid(h, w, tensor.device, tensor.dtype)
    sample_grid = base_grid + flow.permute(0, 2, 3, 1)
    return F.grid_sample(tensor, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=False)


class PyramidalAppearanceFlowNet(nn.Module):
    """Coarse-to-fine dense appearance flow predictor for sharp garment/logo warping."""

    def __init__(self, person_in_ch: int = 12, garment_in_ch: int = 4, base_ch: int = 32):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6

        self.p_stem = nn.Sequential(
            nn.Conv2d(person_in_ch, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            DepthwiseSeparableResBlock(c1),
        )
        self.p_down2 = DownStage(c1, c2, num_blocks=2)
        self.p_down3 = DownStage(c2, c3, num_blocks=2)
        self.p_down4 = DownStage(c3, c4, num_blocks=2)

        self.g_stem = nn.Sequential(
            nn.Conv2d(garment_in_ch, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            DepthwiseSeparableResBlock(c1),
        )
        self.g_down2 = DownStage(c1, c2, num_blocks=2)
        self.g_down3 = DownStage(c2, c3, num_blocks=2)
        self.g_down4 = DownStage(c3, c4, num_blocks=2)

        # Coarse-to-fine flow refinement heads (scales 1/16 -> 1/8 -> 1/4 -> 1/2)
        self.refine4 = self._make_flow_block(c4 * 2, c4)
        self.head4 = nn.Conv2d(c4, 2, kernel_size=3, padding=1)

        self.refine3 = self._make_flow_block(c3 * 2 + 2, c3)
        self.head3 = nn.Conv2d(c3, 2, kernel_size=3, padding=1)

        self.refine2 = self._make_flow_block(c2 * 2 + 2, c2)
        self.head2 = nn.Conv2d(c2, 2, kernel_size=3, padding=1)

        self.refine1 = self._make_flow_block(c1 * 2 + 2, c1)
        self.head1 = nn.Conv2d(c1, 3, kernel_size=3, padding=1)  # 2 flow delta + 1 visibility logit

        # Initialize flow heads near zero so training starts from canonical identity alignment
        for m in [self.head4, self.head3, self.head2, self.head1]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    @staticmethod
    def _make_flow_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            DepthwiseSeparableResBlock(out_ch),
            DepthwiseSeparableResBlock(out_ch),
        )

    def encode_garment(self, garment_rgba: torch.Tensor) -> tuple[torch.Tensor, ...]:
        g1 = self.g_stem(garment_rgba)
        g2 = self.g_down2(g1)
        g3 = self.g_down3(g2)
        return g1, g2, g3, self.g_down4(g3)

    def forward(
        self, person_cond: torch.Tensor, garment_rgba: torch.Tensor,
        garment_features: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        p1 = self.p_stem(person_cond)
        p2 = self.p_down2(p1)
        p3 = self.p_down3(p2)
        p4 = self.p_down4(p3)

        g1, g2, g3, g4 = self.encode_garment(garment_rgba) if garment_features is None else garment_features

        # Level 4 (1/16)
        f4 = self.head4(self.refine4(torch.cat([p4, g4], dim=1)))

        # Level 3 (1/8)
        f3_up = F.interpolate(f4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        g3_w = warp_with_flow(g3, f3_up)
        f3 = f3_up + self.head3(self.refine3(torch.cat([p3, g3_w, f3_up], dim=1)))

        # Level 2 (1/4)
        f2_up = F.interpolate(f3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        g2_w = warp_with_flow(g2, f2_up)
        f2 = f2_up + self.head2(self.refine2(torch.cat([p2, g2_w, f2_up], dim=1)))

        # Level 1 (1/2) -> upsampled to full resolution
        f1_up = F.interpolate(f2, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        g1_w = warp_with_flow(g1, f1_up)
        out1 = self.head1(self.refine1(torch.cat([p1, g1_w, f1_up], dim=1)))
        f1 = f1_up + out1[:, :2]
        vis_half = torch.sigmoid(out1[:, 2:3])

        full_h, full_w = person_cond.shape[-2:]
        flow_full = F.interpolate(f1, size=(full_h, full_w), mode="bilinear", align_corners=False)
        vis_full = F.interpolate(vis_half, size=(full_h, full_w), mode="bilinear", align_corners=False)
        return flow_full, vis_full, [f1, f2, f3, f4]


class TryOnResUNet(nn.Module):
    """Erase-and-Shade synthesis generator with explicit high-frequency texture fusion."""

    def __init__(self, in_ch: int = 17, base_ch: int = 48, stem_stride: int = 1):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, stride=stem_stride, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            DepthwiseSeparableResBlock(c1),
        )
        self.down1 = DownStage(c1, c2, num_blocks=2)
        self.down2 = DownStage(c2, c3, num_blocks=2)
        self.down3 = DownStage(c3, c4, num_blocks=3)
        self.bottleneck = nn.Sequential(
            DepthwiseSeparableResBlock(c4, dilation=2),
            DepthwiseSeparableResBlock(c4, dilation=4),
            DepthwiseSeparableResBlock(c4, dilation=1),
        )
        self.up3 = UpStage(c4, c3, c3, num_blocks=2)
        self.up2 = UpStage(c3, c2, c2, num_blocks=2)
        self.up1 = UpStage(c2, c1, c1, num_blocks=2)

        # Output channels:
        #   0..3 : I_gen RGB (inpainted neck/skin, collar/hem seams, shadows)
        #   3..6 : S_shade RGB multiplicative shading around 1.0 (0.5 .. 1.5)
        #   6..7 : alpha_comp (blend warped sharp texture vs synthesized I_gen)
        #   7..8 : alpha_roi (change region vs untouched person face/arms/background)
        self.out_head = nn.Conv2d(c1, 8, kernel_size=3, padding=1)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        b = self.bottleneck(s4)
        u3 = self.up3(b, s3)
        u2 = self.up2(u3, s2)
        return self.up1(u2, s1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.out_head(self.decode(x))
        if raw.shape[-2:] != x.shape[-2:]:
            raw = F.interpolate(raw, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {
            "i_gen": torch.sigmoid(raw[:, 0:3]),
            "shading": 0.5 + torch.sigmoid(raw[:, 3:6]),
            "alpha_comp": torch.sigmoid(raw[:, 6:7]),
            "alpha_roi_logits": raw[:, 7:8],
            "alpha_roi": torch.sigmoid(raw[:, 7:8]),
        }


class PFWarpTryOnLite(nn.Module):
    """Complete End-to-End Real-Time Virtual Try-On Student Model."""

    def __init__(self, pose_channels: int = 9, flow_base_ch: int = 32, gen_base_ch: int = 48,
                 flow_divisor: int = 1, generator_divisor: int = 1):
        super().__init__()
        self.flow_net = PyramidalAppearanceFlowNet(
            person_in_ch=3 + pose_channels, garment_in_ch=4, base_ch=flow_base_ch
        )
        self.generator = TryOnResUNet(in_ch=3 + pose_channels + 4 + 1, base_ch=gen_base_ch,
                                      stem_stride=generator_divisor)
        self.flow_divisor = flow_divisor
        self.generator_divisor = generator_divisor

    @staticmethod
    def reduce_features(value: torch.Tensor, divisor: int) -> torch.Tensor:
        if divisor == 1:
            return value
        return F.avg_pool2d(value, divisor)

    def encode_garment(self, garment: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.flow_net.encode_garment(self.reduce_features(garment, self.flow_divisor))

    def predict_flow(self, person_cond: torch.Tensor, garment: torch.Tensor,
                     garment_features: tuple[torch.Tensor, ...] | None = None):
        garment_input = self.reduce_features(garment, self.flow_divisor) if garment_features is None else garment
        flow, visibility, pyramid = self.flow_net(
            self.reduce_features(person_cond, self.flow_divisor),
            garment_input,
            garment_features,
        )
        if self.flow_divisor != 1:
            size = person_cond.shape[-2:]
            flow = F.interpolate(flow, size=size, mode="bilinear", align_corners=False)
            visibility = F.interpolate(visibility, size=size, mode="bilinear", align_corners=False)
        return flow, visibility, pyramid

    def forward(
        self,
        person_rgb: torch.Tensor,
        pose_map: torch.Tensor,
        garment_rgba: torch.Tensor,
        prev_flow: torch.Tensor | None = None,
        flow_ema_alpha: float = 1.0,
        prev_shading: torch.Tensor | None = None,
        garment_features: tuple[torch.Tensor, ...] | None = None,
        compose_output: bool = True,
    ) -> dict[str, torch.Tensor]:
        person_cond = torch.cat([person_rgb, pose_map], dim=1)
        flow, vis_mask, pyramid_flows = self.predict_flow(person_cond, garment_rgba, garment_features)

        if prev_flow is not None and flow_ema_alpha < 1.0:
            flow = flow_ema_alpha * flow + (1.0 - flow_ema_alpha) * prev_flow

        warped_rgba = warp_with_flow(garment_rgba, flow)
        warped_rgb = warped_rgba[:, :3]
        warped_alpha = warped_rgba[:, 3:4]

        gen_in = torch.cat([person_cond, warped_rgba, vis_mask], dim=1)
        gen_out = self.generator(gen_in)
        if prev_shading is not None and flow_ema_alpha < 1.0:
            gen_out["shading"] = torch.lerp(prev_shading, gen_out["shading"], flow_ema_alpha)

        shaded_warp = torch.clamp(warped_rgb * gen_out["shading"], 0.0, 1.0)
        # Gate alpha_comp by warped_alpha so outside warped garment we rely purely on i_gen (skin/erasure)
        effective_comp = gen_out["alpha_comp"] * warped_alpha
        inner_tryon = torch.lerp(gen_out["i_gen"], shaded_warp, effective_comp)
        output = {
            "inner_rgb": inner_tryon,
            "warped_rgb": warped_rgb,
            "warped_alpha": warped_alpha,
            "shaded_warp": shaded_warp,
            "i_gen": gen_out["i_gen"],
            "shading": gen_out["shading"],
            "alpha_comp": effective_comp,
            "alpha_roi": gen_out["alpha_roi"],
            "alpha_roi_logits": gen_out["alpha_roi_logits"],
            "vis_mask": vis_mask,
            "flow": flow,
            "pyramid_flows": pyramid_flows,
        }
        if compose_output:
            output["output_rgb"] = torch.lerp(person_rgb, inner_tryon, gen_out["alpha_roi"])
        return output


def second_order_flow_smoothness(flow: torch.Tensor) -> torch.Tensor:
    """Penalizes local curvature tears while allowing smooth 3D perspective & torso rotation."""
    d2x = flow[:, :, :, 2:] - 2.0 * flow[:, :, :, 1:-1] + flow[:, :, :, :-2]
    d2y = flow[:, :, 2:, :] - 2.0 * flow[:, :, 1:-1, :] + flow[:, :, :-2, :]
    return d2x.abs().mean() + d2y.abs().mean()


def fuse_student_for_inference(model: PFWarpTryOnLite) -> PFWarpTryOnLite:
    """Fold frozen BatchNorm into adjacent convolutions in an evaluation copy."""
    from copy import deepcopy
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    fused = deepcopy(model).eval()
    for module in fused.modules():
        if type(module).__module__ == "torchvision.models.resnet":
            for conv_name, bn_name in (("conv1", "bn1"), ("conv2", "bn2"), ("conv3", "bn3")):
                conv, norm = getattr(module, conv_name, None), getattr(module, bn_name, None)
                if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                    setattr(module, conv_name, fuse_conv_bn_eval(conv, norm))
                    setattr(module, bn_name, nn.Identity())
        if isinstance(module, DepthwiseSeparableResBlock):
            module.dw = fuse_conv_bn_eval(module.dw, module.norm1)
            module.pw2 = fuse_conv_bn_eval(module.pw2, module.norm2)
            module.norm1 = nn.Identity()
            module.norm2 = nn.Identity()
        if isinstance(module, nn.Sequential):
            for index in range(len(module) - 1):
                conv, norm = module[index], module[index + 1]
                if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                    module[index] = fuse_conv_bn_eval(conv, norm)
                    module[index + 1] = nn.Identity()
    return fused


class PoseAnchoredFlowNet(nn.Module):
    """Predict a bounded residual around the analytical garment sampling grid."""

    def __init__(self, base_ch=32, divisor=2):
        super().__init__()
        self.divisor = divisor
        c1, c2, c3 = base_ch, 2 * base_ch, 3 * base_ch
        self.stem = DownStage(19, c1, num_blocks=1)
        self.down2 = DownStage(c1, c2, num_blocks=1)
        self.down3 = DownStage(c2, c3, num_blocks=2)
        self.up2 = UpStage(c3, c2, c2, num_blocks=1)
        self.up1 = UpStage(c2, c1, c1, num_blocks=1)
        self.head = nn.Conv2d(c1, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[2] = 2

    def forward(self, person, pose, coarse_warp, uv_prior):
        joined = torch.cat((person, pose, coarse_warp, uv_prior.permute(0, 3, 1, 2).to(person.dtype)), dim=1)
        x = F.avg_pool2d(joined, self.divisor)
        p1 = self.stem(x)
        p2 = self.down2(p1)
        p3 = self.down3(p2)
        raw = self.head(self.up1(self.up2(p3, p2), p1))
        raw = F.interpolate(raw, size=person.shape[-2:], mode="bilinear", align_corners=False)
        return .28 * torch.tanh(raw[:, :2]), raw[:, 2:]


class FullResSkipTryOnUNet(TryOnResUNet):
    """Refine seam, shadow and blend logits on the same pixel grid as the camera crop."""

    def __init__(self, base_ch=48):
        super().__init__(18, base_ch, stem_stride=2)
        self.hr_stem = nn.Sequential(
            nn.Conv2d(18, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(inplace=True),
        )
        self.out_head = nn.Sequential(
            nn.Conv2d(base_ch + 24, 24, 1, bias=False), nn.BatchNorm2d(24), nn.SiLU(inplace=True),
            DepthwiseSeparableResBlock(24), nn.Conv2d(24, 8, 3, padding=1),
        )

    def forward(self, x):
        context = F.interpolate(self.decode(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        raw = self.out_head(torch.cat((context, self.hr_stem(x)), dim=1))
        return {
            "i_gen": raw[:, :3].sigmoid(), "shading": .5 + raw[:, 3:6].sigmoid(),
            "alpha_comp_logits": raw[:, 6:7], "alpha_roi_logits": raw[:, 7:8],
        }


class PFWarpTryOnV20(nn.Module):
    """Full V2.0 student with analytical conditioning shared across training and serving."""

    def __init__(self, flow_base_ch=32, gen_base_ch=48, flow_divisor=2):
        super().__init__()
        self.flow_net = PoseAnchoredFlowNet(flow_base_ch, flow_divisor)
        self.generator = FullResSkipTryOnUNet(gen_base_ch)

    def forward(self, person, points, garment, anchors, prev_flow=None, flow_ema_alpha=1.,
                prev_shading=None, compose_output=True, flow_only=False, conditions=None):
        if conditions is None:
            conditions = camera_conditions(points.float(), anchors, *person.shape[-2:])
        pose, uv = conditions
        pose = pose.to(person.dtype)
        coarse_warp = F.grid_sample(garment, uv.to(garment.dtype), align_corners=False)
        delta, vis_logits = self.flow_net(person, pose, coarse_warp, uv)
        if prev_flow is not None:
            delta = torch.lerp(prev_flow, delta, flow_ema_alpha)
        grid = uv + delta.permute(0, 2, 3, 1).float()
        warped = F.grid_sample(garment, grid.to(garment.dtype), align_corners=False)
        vis = vis_logits.sigmoid()
        rgb, alpha = warped[:, :3], warped[:, 3:4]
        head = pose[:, 9:10]
        out = {
            "flow": delta, "uv_prior": uv, "sample_grid": grid, "vis_logits": vis_logits, "vis_mask": vis,
            "warped_rgb": rgb, "warped_alpha": alpha, "head_keepout": head,
        }
        if flow_only:
            roi = vis * alpha * (1 - head) * (1 - pose[:, 8:9].clamp(0, 1))
            out.update(alpha_roi=roi, shading=torch.ones_like(rgb), output_rgb=torch.lerp(person, rgb, roi))
            return out
        result = self.generator(torch.cat((person, pose, warped, vis.to(person.dtype)), dim=1))
        shading = result["shading"]
        if prev_shading is not None:
            shading = torch.lerp(prev_shading, shading, flow_ema_alpha)
        alpha_comp = result["alpha_comp_logits"].sigmoid() * alpha
        roi_logits = result["alpha_roi_logits"] - 12. * head
        # The soft prior makes the seam trainable. The core head region is an exact identity constraint.
        roi = roi_logits.sigmoid() * (1. - head)
        inner = torch.lerp(result["i_gen"].to(person.dtype), (rgb * shading).clamp(0, 1), alpha_comp)
        out.update(result, shading=shading, alpha_comp=alpha_comp, alpha_roi_logits=roi_logits,
                   alpha_roi=roi, inner_rgb=inner)
        if compose_output:
            out["output_rgb"] = torch.lerp(person, inner, roi)
        return out
