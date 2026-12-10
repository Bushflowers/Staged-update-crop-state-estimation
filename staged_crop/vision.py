"""Shared frozen public DINOv3 ViT-B/16, retaining CLS and spatial tokens."""

from collections import defaultdict
from math import ceil
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

@dataclass(frozen=True)
class VisionConfig:
    pretrained: bool = True
    weights_path: str | None = None
    short_edge: int = 384
    long_edge: int = 672
    images_per_batch: int = 16

DINO_NAME = "vit_base_patch16_dinov3.lvd1689m"


@dataclass(frozen=True)
class VisualFeatures:
    cls: Tensor
    patches: Tensor
    patch_valid: Tensor


class FrozenDINOv3(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        import timm

        overlay = None
        if config.weights_path:
            path = Path(config.weights_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"DINOv3 weights not found: {path}")
            overlay = {"file": str(path), "source": "file"}
        self.network = timm.create_model(
            DINO_NAME,
            pretrained=config.pretrained or overlay is not None,
            pretrained_cfg_overlay=overlay,
            num_classes=0,
            dynamic_img_size=True,
        )
        self.width = self.network.embed_dim
        self.patch_size = self.network.patch_embed.patch_size[0]
        self.config = config
        self.network.requires_grad_(False)
        for field in ("mean", "std"):
            rgb = torch.tensor(self.network.pretrained_cfg[field]).view(1, 3, 1, 1)
            self.register_buffer(field, rgb, persistent=False)
        self.train(False)

    def train(self, mode: bool = True):
        # Evaluation mode stays fixed while the source adapters learn.
        return super().train(False)

    def forward(self, images: Tensor, pixel_valid: Tensor | None = None) -> VisualFeatures:
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[0] == 0:
            raise ValueError("DINOv3 expects a nonempty batch [M,3,H,W] of valid images")
        groups = defaultdict(list)
        if pixel_valid is None:
            groups[tuple(images.shape[-2:])] = list(range(images.shape[0]))
            crops = images
            masks = None
        else:
            if pixel_valid.shape != (images.shape[0], *images.shape[-2:]):
                raise ValueError("visual pixel_valid must have shape [M,H,W]")
            crops, masks = [], []
            for index, mask in enumerate(pixel_valid.bool()):
                rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
                cols = mask.any(dim=0).nonzero(as_tuple=True)[0]
                if rows.numel() == 0:
                    raise ValueError("a visual frame passed to DINOv3 must include image pixels")
                top, bottom = rows[[0, -1]].tolist()
                left, right = cols[[0, -1]].tolist()
                bottom, right = bottom + 1, right + 1
                crops.append(images[index, :, top:bottom, left:right])
                masks.append(mask[top:bottom, left:right])
                groups[(bottom - top, right - left)].append(index)

        all_ids, all_features = [], []
        for indices in groups.values():
            chunk_size = self.config.images_per_batch
            for start in range(0, len(indices), chunk_size):
                batch_indices = indices[start:start + chunk_size]
                frames = crops[batch_indices] if masks is None else torch.stack([crops[i] for i in batch_indices])
                valid = None if masks is None else torch.stack([masks[i] for i in batch_indices])
                all_features.append(self._extract(frames, valid))
                all_ids.extend(batch_indices)

        order = torch.tensor(all_ids, device=images.device).argsort()
        max_tokens = max(f.patches.shape[1] for f in all_features)
        cls = torch.cat([f.cls for f in all_features], dim=0)
        patches = torch.cat([F.pad(f.patches, (0, 0, 0, max_tokens - f.patches.shape[1]))
                             for f in all_features], dim=0)
        valid = torch.cat([F.pad(f.patch_valid, (0, max_tokens - f.patch_valid.shape[1]))
                           for f in all_features], dim=0)
        return VisualFeatures(cls[order], patches[order], valid[order])

    @torch.no_grad()
    def _extract(self, images: Tensor, pixel_valid: Tensor | None) -> VisualFeatures:
        height, width = images.shape[-2:]
        ratio = min(self.config.short_edge / min(height, width), self.config.long_edge / max(height, width))
        size = max(round(height * ratio), 1), max(round(width * ratio), 1)
        rgb = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        resize = {"size": size, "mode": "bilinear", "align_corners": False, "antialias": True}
        if pixel_valid is None:
            rgb = F.interpolate(rgb, **resize)
            support = torch.ones((images.shape[0], 1, *size), device=rgb.device, dtype=torch.bool)
        else:
            # Normalize by real pixel support when resizing masked images.
            mask = pixel_valid[:, None]
            coverage = F.interpolate(mask.float(), **resize)
            rgb = F.interpolate(rgb.masked_fill(~mask, 0), **resize) / coverage.clamp_min(1e-6)
            support = coverage > 0
        rgb = (rgb - self.mean) / self.std
        rgb = rgb.masked_fill(~support, 0).to(self.network.patch_embed.proj.weight.dtype)
        bottom = -size[0] % self.patch_size
        right = -size[1] % self.patch_size
        rgb = F.pad(rgb, (0, right, 0, bottom))
        support = F.pad(support, (0, right, 0, bottom))
        patch_valid = F.max_pool2d(support.float(), self.patch_size, self.patch_size).flatten(1).bool()
        prefix = self.network.num_prefix_tokens
        keys = torch.cat((patch_valid.new_ones((rgb.shape[0], prefix)), patch_valid), dim=1)
        # SDPA mask keeps invalid patch keys out of the frozen representation as well.
        features = self.network.forward_features(rgb, attn_mask=keys[:, None, None, :])
        patches = features[:, prefix:].masked_fill(~patch_valid[:, :, None], 0)
        return VisualFeatures(features[:, 0], patches, patch_valid)


SUMMARY = ("cls", "mean", "top_left", "top_right", "bottom_left", "bottom_right", "deviation")

def feature_grid(config, h, w):
    ratio = min(config.short_edge / min(h, w), config.long_edge / max(h, w))
    return ceil(max(round(h * ratio), 1) / 16), ceil(max(round(w * ratio), 1) / 16)

def frame_summary(block, chunk=8):
    bank = torch.empty((len(block["cls"]), len(SUMMARY), 768), dtype=torch.float16)
    bank[:, 0] = block["cls"]
    groups = defaultdict(list)
    for i, grid in enumerate(block["grid"].tolist()):
        groups[tuple(grid)].append(i)
    for (height, width), indices in groups.items():
        coords = torch.arange(height * width)
        rows, cols = coords // width, coords % width
        top, left = rows < height / 2, cols < width / 2
        masks = torch.stack((torch.ones_like(top), top & left, top & ~left, ~top & left, ~top & ~left))
        for index in torch.tensor(indices).split(chunk):
            valid = block["valid"][index, :height*width]
            patches = block["patches"][index, :height*width].float().masked_fill(~valid[..., None], 0)
            keep = masks[None] & valid[:, None]
            content = (keep.float() @ patches) / keep.sum(-1, keepdim=True).clamp_min(1)
            variance = patches.square().sum(1) / valid.sum(1, keepdim=True).clamp_min(1) - content[:, 0].square()
            bank[index, 1:-1] = content.half()
            bank[index, -1] = variance.clamp_min(0).sqrt().half()
    return bank

@torch.inference_mode()
def extract_descriptors(backbone, images, source):
    """Extract compact CPU descriptors for equal-size RGB frames."""
    if source not in {"PHONE", "STA"} or images.ndim != 4 or not len(images) or images.shape[1] != 3:
        raise ValueError("Expected nonempty PHONE or STA RGB frames [N,3,H,W]")
    device = next(backbone.parameters()).device
    grid = feature_grid(backbone.config, *images.shape[-2:])
    descriptors = []
    for block in images.split(backbone.config.images_per_batch):
        block = block.to(device)
        mask = torch.ones((len(block), *block.shape[-2:]), device=device, dtype=torch.bool) if source == "PHONE" else None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            features = backbone._extract(block, mask)
        descriptors.append(frame_summary(dict(cls=features.cls.cpu().half(), patches=features.patches.cpu().half(),
                                              valid=features.patch_valid.cpu(), grid=torch.tensor([grid]*len(block)))))
    return torch.cat(descriptors)
