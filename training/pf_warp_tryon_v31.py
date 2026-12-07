"""Pretrained V3.1 correspondence and semantic garment rendering."""
import math
from pathlib import Path

from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    ConvNeXt_Tiny_Weights, MobileNet_V3_Large_Weights,
    convnext_tiny, mobilenet_v3_large, resnet34,
)
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
from torchvision.models.optical_flow._utils import grid_sample as sample_pixels, upsample_flow
from torchvision.models.optical_flow.raft import MaskPredictor

from training.archive import sha256
from training.pf_warp_tryon_v30 import resize
from training.pose_and_losses import UV_PRIOR_V30, camera_conditions_v30


BACKBONES = {
    "resnet34": (resnet34, None),
    "convnext_tiny": (convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "mobilenet_v3_large": (mobilenet_v3_large, MobileNet_V3_Large_Weights.IMAGENET1K_V2),
}
FLOW_WEIGHTS = Raft_Small_Weights.C_T_V2
SEMANTIC_WEIGHTS_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
RESNET34_CARD = "https://huggingface.co/timm/resnet34.ra4_e3600_r224_in1k"
RESNET34_REVISION = "3d148ac100644e64a44c430675df721acddd3300"
RESNET34_URL = f"{RESNET34_CARD}/resolve/{RESNET34_REVISION}/model.safetensors"
RESNET34_SHA256 = "efaf289437d52469c302784a482d5a7137565683f16bffc1cba5108ff2f855ad"


def resnet34_pretrained_path():
    path = Path(torch.hub.get_dir()) / "checkpoints" / "resnet34-ra4-efaf2894.safetensors"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(RESNET34_URL, str(path), hash_prefix=RESNET34_SHA256, progress=False)
    if sha256(path) != RESNET34_SHA256:
        raise ValueError("ResNet34 pretrained checkpoint SHA-256 mismatch")
    return path


def tied_rgb_stem(original, channels):
    options = dict(kernel_size=original.kernel_size, stride=original.stride, padding=original.padding,
                   dilation=original.dilation, bias=original.bias is not None)
    adjusted = nn.Conv2d(channels, original.out_channels, **options)
    with torch.no_grad():
        adjusted.weight.zero_()
        adjusted.weight[:, :3].copy_(original.weight)
        if original.bias is not None:
            adjusted.bias.copy_(original.bias)
    return adjusted


def lateral(source, width):
    return nn.Sequential(nn.Conv2d(source, width, 1, bias=False), nn.BatchNorm2d(width), nn.SiLU())


class SynthesisEncoder(nn.Module):
    def __init__(self, backbone, pretrained):
        super().__init__()
        builder, weights = BACKBONES[backbone]
        base = builder(weights=weights if pretrained else None)
        if backbone == "resnet34":
            if pretrained:
                base.load_state_dict(load_file(resnet34_pretrained_path()), strict=True)
            base.conv1 = tied_rgb_stem(base.conv1, 24)
            self.blocks = nn.ModuleList([
                nn.Sequential(base.conv1, base.bn1, base.relu),
                nn.Sequential(base.maxpool, base.layer1),
                base.layer2, base.layer3, base.layer4,
            ])
            strides, self.widths = (2, 4, 8, 16, 32), (64, 64, 128, 256, 512)
        elif backbone == "convnext_tiny":
            base.features[0][0] = tied_rgb_stem(base.features[0][0], 24)
            self.blocks = nn.ModuleList(nn.Sequential(*base.features[i:i + 2]) for i in range(0, 8, 2))
            strides, self.widths = (4, 8, 16, 32), (96, 192, 384, 768)
        else:
            base.features[0][0] = tied_rgb_stem(base.features[0][0], 24)
            stages = (0, 2, 4, 7, 13, 16)
            self.blocks = nn.ModuleList(nn.Sequential(*base.features[a:b]) for a, b in zip(stages, stages[1:]))
            strides, self.widths = (2, 4, 8, 16, 32), (16, 24, 40, 112, 160)
        self.shade_index = strides.index(8)

    def forward(self, x):
        activations = []
        for block in self.blocks:
            x = block(x)
            activations.append(x)
        return activations


class SemanticSynthesis(nn.Module):
    def __init__(self, backbone, pretrained, scale=1.):
        super().__init__()
        self.encoder = SynthesisEncoder(backbone, pretrained)
        self.scale = scale
        width = 64
        self.lateral = nn.ModuleList(lateral(c, width) for c in self.encoder.widths)
        self.smooth = nn.ModuleList(nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.BatchNorm2d(width), nn.SiLU()) for _ in self.encoder.widths[:-1])
        self.shade_head = nn.Conv2d(width, 3, 3, padding=1)
        self.hr_stem = nn.Sequential(nn.Conv2d(24, 12, 3, padding=1, bias=False), nn.BatchNorm2d(12), nn.SiLU())
        self.hr_head = nn.Conv2d(width + 12, 8, 1)
        self.register_buffer("mean", torch.tensor((.485, .456, .406))[None, :, None, None])
        self.register_buffer("std", torch.tensor((.229, .224, .225))[None, :, None, None])
        nn.init.zeros_(self.shade_head.weight)
        nn.init.constant_(self.shade_head.bias, .18232)
        with torch.no_grad():
            self.hr_head.bias[6:].fill_(-4)

    def forward(self, joined):
        dims = joined.shape[-2:]
        normalized = torch.cat(((joined[:, :3] - self.mean) / self.std, joined[:, 3:]), dim=1)
        if self.scale != 1.:
            normalized = resize(normalized, tuple(max(32, round(size * self.scale)) for size in dims))
        features = self.encoder(normalized)
        x = self.lateral[-1](features[-1])
        for i in reversed(range(len(features) - 1)):
            skip = self.lateral[i](features[i])
            x = self.smooth[i](resize(x, skip.shape[-2:]) + skip)
            if i == self.encoder.shade_index:
                shading = self.shade_head(x)
        shade = .52 + .88 * resize(F.avg_pool2d(shading, 3, 1, 1, count_include_pad=False), dims).sigmoid()
        weight = self.hr_head.weight
        width = x.shape[1]
        # A pointwise projection commutes with bilinear resize. Project the
        # 64-channel context before upsampling to avoid a full-size feature tensor.
        context = F.conv2d(x, weight[:, :width].contiguous(), self.hr_head.bias)
        detail = F.conv2d(self.hr_stem(joined), weight[:, width:].contiguous())
        return resize(context, dims) + detail, shade


class PretrainedClothFlow(nn.Module):
    """RAFT uses the body as the query so its offsets form an inverse garment sampling grid."""
    def __init__(self, pretrained=True, scale=1.):
        super().__init__()
        self.raft = raft_small(weights=FLOW_WEIGHTS if pretrained else None, progress=False)
        self.scale = scale
        self.context_adapter = nn.Conv2d(16, 3, 1, bias=False)
        nn.init.zeros_(self.context_adapter.weight)
        self.global_head = nn.Sequential(nn.Conv2d(256, 64, 1), nn.SiLU(), nn.Conv2d(64, 2, 1))
        nn.init.zeros_(self.global_head[-1].weight)
        nn.init.zeros_(self.global_head[-1].bias)
        self.convex = MaskPredictor(in_channels=self.raft.update_block.hidden_state_size, hidden_size=48)
        nn.init.zeros_(self.convex.conv.weight)
        nn.init.zeros_(self.convex.conv.bias)
        side = 2 * self.raft.corr_block.radius + 1
        axis = torch.linspace(-self.raft.corr_block.radius, self.raft.corr_block.radius, side)
        self.register_buffer("neighbors", torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1)[None],
                             persistent=False)

    def correlation(self, centers):
        batch, _, h, w = centers.shape
        points = centers.permute(0, 2, 3, 1).reshape(batch * h * w, 1, 1, 2)
        indexed = []
        for level in self.raft.corr_block.corr_pyramid:
            grid = (points + self.neighbors).to(level.dtype)
            val = sample_pixels(level, grid, align_corners=True).reshape(batch, h, w, -1)
            indexed.append(val)
            points = points * .5
        return torch.cat(indexed, -1).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

    def forward(self, person, pose, semantic, garment, uv):
        h, w = person.shape[-2:]
        # RAFT's stride-eight feature maps must divide evenly into the 4x4 MPS pool.
        ih = max(128, math.ceil(h * self.scale / 32) * 32)
        iw = max(128, math.ceil(w * self.scale / 32) * 32)
        initial = F.grid_sample(garment, uv.to(garment.dtype), align_corners=False)
        query_rgb = resize(person, (ih, iw)) * 2 - 1 if (ih, iw) != (h, w) else person * 2 - 1
        initial_rgb = resize(initial[:, :3], (ih, iw)) * 2 - 1 if (ih, iw) != (h, w) else initial[:, :3] * 2 - 1
        feat_cloth, feat_body = self.raft.feature_encoder(torch.cat((initial_rgb, query_rgb), 0)).chunk(2, 0)
        joint = torch.cat((feat_body, feat_cloth), 1)
        control = .35 * self.global_head(F.adaptive_avg_pool2d(joint, (4, 4))).tanh()
        global_flow = resize(control, (h, w), "bicubic")
        aligned_uv = uv + global_flow.permute(0, 2, 3, 1).float()

        # Adjust the coarse cloth features on the same image-domain TPS before correlation.
        small_global = resize(global_flow, feat_cloth.shape[-2:]).permute(0, 2, 3, 1).float()
        small_uv = resize(uv.permute(0, 3, 1, 2), feat_cloth.shape[-2:]).permute(0, 2, 3, 1)
        shift = uv_to_image_displacement(small_uv, small_global)
        fh, fw = feat_cloth.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(fh, device=person.device), torch.arange(fw, device=person.device),
                                indexing="ij")
        centers = torch.stack((xx, yy), 0).to(feat_cloth.dtype)[None]
        grid = torch.stack(((xx + .5) * (2 / fw) - 1, (yy + .5) * (2 / fh) - 1), -1)[None]
        feat_cloth = F.grid_sample(feat_cloth, (grid + shift).to(feat_cloth.dtype), align_corners=False)
        if self.training and feat_body.device.type == "cuda" and feat_body.dtype == torch.float16:
            # RAFT normalizes its pairwise dot products after the matmul, so
            # float16 can overflow before the normalization takes effect.
            with torch.autocast("cuda", enabled=False):
                self.raft.corr_block.build_pyramid(feat_body.float(), feat_cloth.float())
        else:
            self.raft.corr_block.build_pyramid(feat_body, feat_cloth)
        context_input = self.context_adapter(torch.cat((pose, semantic), 1))
        if context_input.shape[-2:] != (ih, iw):
            context_input = resize(context_input, (ih, iw))
        hidden, context = self.raft.context_encoder(query_rgb + context_input).split(
            (self.raft.update_block.hidden_state_size,
             160 - self.raft.update_block.hidden_state_size), 1)
        hidden, context = hidden.tanh(), context.relu()
        current = centers.expand(len(person), -1, -1, -1)
        for _ in range(4):
            current = current.detach()
            corr = self.correlation(current)
            hidden, correction = self.raft.update_block(hidden, context, corr, current - centers)
            current = current + correction
        displacement = upsample_flow(current - centers, self.convex(hidden))
        if (ih, iw) != (h, w):
            displacement = resize(displacement, (h, w))
        displacement = displacement * displacement.new_tensor((2 / iw, 2 / ih))[None, :, None, None]
        px = displacement.permute(0, 2, 3, 1).float()
        delta_local = image_to_uv_displacement(aligned_uv, px)
        delta_local = .19 * (delta_local / .19).tanh()
        return initial, control, global_flow, delta_local.permute(0, 3, 1, 2)


def uv_derivatives(grid):
    h, w = grid.shape[1:3]
    dx = grid[:, :, 1:] - grid[:, :, :-1]
    dy = grid[:, 1:] - grid[:, :-1]
    d_dx = torch.cat((dx, dx[:, :, -1:]), dim=2) * (w / 2)
    d_dy = torch.cat((dy, dy[:, -1:]), dim=1) * (h / 2)
    return d_dx, d_dy


def image_to_uv_displacement(grid, offset):
    dx, dy = uv_derivatives(grid)
    return dx * offset[..., :1] + dy * offset[..., 1:]


def uv_to_image_displacement(grid, offset):
    dx, dy = uv_derivatives(grid)
    ax, bx = dx.unbind(-1)
    ay, by = dy.unbind(-1)
    u, v = offset.unbind(-1)
    det = ax * by - ay * bx
    stable = torch.where(det >= 0, det.clamp_min(.01), det.clamp_max(-.01))
    return torch.stack(((by * u - ay * v) / stable, (ax * v - bx * u) / stable), dim=-1)


def dilate_mask(mask, radius):
    size = 2 * radius + 1
    if mask.device.type == "mps":
        # A square maximum equals the consecutive horizontal and vertical maxima.
        horizontal = F.max_pool2d(mask, (1, size), stride=1, padding=(0, radius))
        return F.max_pool2d(horizontal, (size, 1), stride=1, padding=(radius, 0))
    return F.max_pool2d(mask, size, stride=1, padding=radius)


class PFWarpTryOnV31(nn.Module):
    def __init__(self, backbone="resnet34", pretrained=True, raft_scale=1.0, synthesis_scale=1.0,
                 pretrained_correspondence=True):
        super().__init__()
        self.flow = PretrainedClothFlow(pretrained and pretrained_correspondence, raft_scale)
        if pretrained and not pretrained_correspondence:
            # Begin with the calibrated pose warp and learn the residual on our own pairs.
            residual = self.flow.raft.update_block.flow_head.conv2
            nn.init.zeros_(residual.weight)
            nn.init.zeros_(residual.bias)
        self.synthesis = SemanticSynthesis(backbone, pretrained, synthesis_scale)
        self.register_buffer("uv_coefficients", torch.tensor(UV_PRIOR_V30))

    def forward(self, person, points, garment, anchors, semantic, conditions=None,
                prev_flow=None, prev_shading=None, flow_ema_alpha=1., compose_output=True, flow_only=False):
        if conditions is None:
            conditions = camera_conditions_v30(points.float(), anchors, *person.shape[-2:], self.uv_coefficients.float())
        pose, uv = conditions
        pose = pose.to(person.dtype)
        parse = resize(semantic.to(person.dtype), person.shape[-2:])
        initial, control, global_flow, local = self.flow(person, pose, parse, garment, uv)
        delta = global_flow + local
        if prev_flow is not None:
            delta = torch.lerp(prev_flow, delta, flow_ema_alpha)
        grid = uv + delta.permute(0, 2, 3, 1).float()
        warp = F.grid_sample(garment, grid.to(garment.dtype), align_corners=False)
        rgb, alpha = warp[:, :3], warp[:, 3:]
        identity = (parse[:, 1:2] + parse[:, 3:4]).clamp(0, 1)
        face_core = dilate_mask((identity >= .50).to(person.dtype), 2)
        head = torch.maximum(pose[:, 9:10], torch.maximum(identity, face_core))
        results = dict(coarse_warp=initial, flow=delta, sample_grid=grid, uv_prior=uv, warped_rgb=rgb,
                       warped_alpha=alpha, head_keepout=head, delta_tps_4x4=control, delta_local=local)
        if flow_only:
            return results
        border = 4 * alpha * (1 - alpha)
        raw, shading = self.synthesis(torch.cat((person, pose, parse, warp, border), 1))
        if prev_shading is not None:
            shading = torch.lerp(prev_shading, shading, flow_ema_alpha)
        generated = raw[:, :3].sigmoid()
        shaded = (rgb * shading + .06 * raw[:, 3:6].tanh() * border).clamp(0, 1)
        fg_logits = raw[:, 6:7]
        foreground = fg_logits.sigmoid()
        old_clothes = dilate_mask(parse[:, 4:5], 5)
        # The original clothes and the pose-anchored garment define where an edit
        # can appear, even when the learned residual grid drifts into the room.
        garment_support = (old_clothes > .15) | (initial[:, 3:4] >= .03)
        editable = (1 - head) * garment_support
        cloth_mask = alpha * (1 - foreground) * editable
        erase_logits = raw[:, 7:8] - 12 * head
        erase = erase_logits.sigmoid() * editable * old_clothes.clamp(.15, 1.)
        visible_core = (alpha >= .985) & (foreground <= .5)
        erase = erase.masked_fill(visible_core, 0.)
        erased_person = torch.lerp(person, generated, erase)
        outside = (1 - cloth_mask) * erase
        edit_alpha = cloth_mask + outside
        edit_rgb = (cloth_mask * shaded + outside * generated) / edit_alpha.clamp_min(1e-5)
        results.update(i_inpaint=generated, shading=shading, shaded_cloth=shaded,
                       cloth_mask=cloth_mask, erased_person=erased_person, erase_logits=erase_logits,
                       erase_mask=erase, fg_occ_logits=fg_logits, fg_occ=foreground,
                       edit_alpha=edit_alpha, edit_rgb=edit_rgb)
        if compose_output:
            results["output_rgb"] = torch.lerp(erased_person, shaded, cloth_mask)
        return results
