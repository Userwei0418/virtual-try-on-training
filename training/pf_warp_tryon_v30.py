"""Pose-calibrated global and local fabric warps with independent old-clothing erasure."""
import torch
from torch import nn
from torch.nn import functional as F

from training.pf_warp_tryon_model import DownStage, UpStage, TryOnResUNet
from training.pose_and_losses import UV_PRIOR_V30, camera_conditions_v30


def resize(value, to, mode="bilinear"):
    return F.interpolate(value, size=to, mode=mode, align_corners=False)


class GlobalTPSResidualFlowNet(nn.Module):
    def __init__(self, base_ch=32):
        super().__init__()
        c1, c2, c3, c4 = (base_ch * scale for scale in (1, 2, 3, 4))
        self.down1 = DownStage(19, c1, num_blocks=1)
        self.down2 = DownStage(c1, c2, num_blocks=1)
        self.down3 = DownStage(c2, c3, num_blocks=1)
        self.down4 = DownStage(c3, c4, num_blocks=2)
        self.control_features = nn.Sequential(nn.Conv2d(c4, 64, 1), nn.SiLU(), nn.Conv2d(64, 2, 1))
        self.up3 = UpStage(c4, c3, c3, num_blocks=1)
        self.up2 = UpStage(c3, c2, c2, num_blocks=1)
        self.up1 = UpStage(c2, c1, c1, num_blocks=1)
        self.residual_head = nn.Conv2d(c1, 3, 3, padding=1)
        for head in (self.control_features[-1], self.residual_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, person, pose, coarse_warp, uv):
        x = torch.cat((person, pose, coarse_warp, uv.permute(0, 3, 1, 2).to(person.dtype)), 1)
        p1 = self.down1(x)
        p2 = self.down2(p1)
        p3 = self.down3(p2)
        p4 = self.down4(p3)
        controls = .35 * self.control_features(F.adaptive_avg_pool2d(p4, (4, 4))).tanh()
        local = self.residual_head(self.up1(self.up2(self.up3(p4, p3), p2), p1))
        shape = person.shape[-2:]
        return controls, resize(controls, shape, "bicubic"), .16 * resize(local[:, :2], shape).tanh(), resize(local[:, 2:], shape)


class FullResDecoupledTryOnUNet(TryOnResUNet):
    def __init__(self, base_ch=48):
        super().__init__(19, base_ch, stem_stride=2)
        self.shade_head = nn.Conv2d(3 * base_ch, 3, 3, padding=1)
        self.hr_stem = nn.Sequential(nn.Conv2d(19, 16, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(16), nn.SiLU(inplace=True))
        self.context = nn.Sequential(nn.Conv2d(base_ch, 16, 1, bias=False),
                                     nn.BatchNorm2d(16), nn.SiLU(inplace=True))
        self.out_head = nn.Conv2d(32, 8, 3, padding=1)
        nn.init.zeros_(self.shade_head.weight)
        nn.init.constant_(self.shade_head.bias, .18232)
        with torch.no_grad():
            self.out_head.bias[6:].fill_(-4.)

    def forward(self, x):
        s1 = self.stem(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        u3 = self.up3(self.bottleneck(self.down3(s3)), s3)
        u1 = self.up1(self.up2(u3, s2), s1)
        shade_lowres = F.avg_pool2d(self.shade_head(u3), 3, 1, 1, count_include_pad=False)
        shape = x.shape[-2:]
        raw = self.out_head(torch.cat((resize(self.context(u1), shape), self.hr_stem(x)), 1))
        return raw, .52 + .88 * resize(shade_lowres, shape).sigmoid()


class PFWarpTryOnV30(nn.Module):
    def __init__(self, flow_base_ch=32, gen_base_ch=48):
        super().__init__()
        self.flow_net = GlobalTPSResidualFlowNet(flow_base_ch)
        self.generator = FullResDecoupledTryOnUNet(gen_base_ch)
        self.register_buffer("uv_coefficients", torch.tensor(UV_PRIOR_V30))

    def forward(self, person, points, garment, anchors, prev_flow=None, flow_ema_alpha=1.,
                prev_shading=None, compose_output=True, flow_only=False, conditions=None):
        if conditions is None:
            conditions = camera_conditions_v30(points.float(), anchors, *person.shape[-2:], self.uv_coefficients.float())
        pose, uv = conditions
        pose = pose.to(person.dtype)
        coarse = F.grid_sample(garment, uv.to(garment.dtype), align_corners=False)
        controls, global_flow, local_flow, coarse_fg = self.flow_net(person, pose, coarse, uv)
        flow = global_flow + local_flow
        if prev_flow is not None:
            flow = torch.lerp(prev_flow, flow, flow_ema_alpha)
        grid = uv + flow.permute(0, 2, 3, 1).float()
        warped = F.grid_sample(garment, grid.to(garment.dtype), align_corners=False)
        rgb, alpha, head = warped[:, :3], warped[:, 3:], pose[:, 9:10]
        result = dict(flow=flow, delta_tps_4x4=controls, delta_global=global_flow, delta_local=local_flow,
                      sample_grid=grid, uv_prior=uv, coarse_warp=coarse, warped_rgb=rgb,
                      warped_alpha=alpha, head_keepout=head)
        if flow_only:
            return result
        border = 4 * alpha * (1 - alpha)
        raw, shading = self.generator(torch.cat((person, pose, warped, coarse_fg.sigmoid(), border), 1))
        if prev_shading is not None:
            shading = torch.lerp(prev_shading, shading, flow_ema_alpha)
        inpaint = raw[:, :3].sigmoid()
        seam = .06 * raw[:, 3:6].tanh() * border
        fg_logits = raw[:, 6:7] + coarse_fg
        fg = fg_logits.sigmoid()
        erase_logits = raw[:, 7:8] - 12 * head
        erase_alpha = erase_logits.sigmoid() * (1 - head)
        erase_mask = erase_alpha * (1 - head)
        cloth = alpha * (1 - fg) * (1 - head)
        shaded = (rgb * shading + seam).clamp(0, 1)
        erased_person = torch.lerp(person, inpaint, erase_mask)
        outside = erase_mask * (1 - cloth)
        edit_alpha = cloth + outside
        edit_rgb = (cloth * shaded + outside * inpaint) / edit_alpha.clamp_min(1e-5)
        result.update(shading=shading, seam_trim=seam, i_inpaint=inpaint, shaded_cloth=shaded,
                      cloth_mask=cloth, erase_mask=erase_mask, erase_logits=erase_logits,
                      fg_occ=fg, fg_occ_logits=fg_logits, erased_person=erased_person,
                      edit_rgb=edit_rgb, edit_alpha=edit_alpha)
        if compose_output:
            result["output_rgb"] = torch.lerp(erased_person, shaded, cloth)
        return result
