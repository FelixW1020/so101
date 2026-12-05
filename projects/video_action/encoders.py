"""Image encoders: turn one camera image into one feature vector.

This is the variable in the study. Same task, same data, same IDM head; only the "eyes" change:

  scratch   ResNet-18 with random weights, trained only on your demos.
            Has to learn what a block, a claw and a bin look like from very little data.
  imagenet  ResNet-18 pretrained on ImageNet (still photos), fine-tuned on your demos.
            Knows objects and edges, but has never seen motion.
  vjepa2    Meta's V-JEPA 2 ViT-L, pretrained on over a million hours of internet video by predicting
            hidden parts of clips. Frozen: we only read its features. This is the closest
            open stand-in for Rhoda's video-pretrained model.

The question: does an encoder that learned from video need fewer robot demos?

Added for the robustness study (projects/idm_robustness):

  vjepa2_clip  V-JEPA 2 ViT-L, frozen, fed the two frames as one clip so it sees the motion. Its
               patch tokens are kept (pooled to an 8 x 8 grid per time step) and a small attentive
               probe (learned queries attending over the tokens) reads them, instead of one average.
  dinov2_joint DINOv2 ViT-L, frozen, but one probe reads both frames' token grids together, as the
               vjepa2_clip probe does. Separates "video pretraining" from "seeing both frames at once".
  dinov2       DINOv2 ViT-L, frozen, one image at a time, same probe. A control: a large pretrained
               ViT that never saw video.

Encoders come in two kinds. "frame" encoders see one image and return a vector (or tokens for the
probe); "pair" encoders see both frames together and return tokens.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ResNetEncoder(nn.Module):
    kind, tokens = "frame", False

    def __init__(self, pretrained: bool):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        net.fc = nn.Identity()  # drop the ImageNet classifier; keep the 512-d features
        self.net = net
        self.dim = 512
        self.trainable = True
        self.pretrained = pretrained

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        return self.net(x)


class VJEPA2Encoder(nn.Module):
    """Frozen V-JEPA 2. Each image is fed as a 2-frame still clip (the model's smallest time unit)
    and its patch tokens are averaged into one vector."""

    MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
    kind, tokens = "frame", False

    def __init__(self):
        super().__init__()
        from transformers import AutoModel  # only needed for this encoder

        self.net = AutoModel.from_pretrained(self.MODEL_ID).eval()
        for p in self.net.parameters():
            p.requires_grad = False
        self.dim = self.net.config.hidden_size
        self.trainable = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.interpolate(x, size=256, mode="bilinear", antialias=True)
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        clip = x.unsqueeze(1).repeat(1, 2, 1, 1, 1)  # (B, T=2, 3, 256, 256)
        tokens = self.net(pixel_values_videos=clip, skip_predictor=True).last_hidden_state
        return tokens.mean(dim=1)


def pool_grid(tokens: torch.Tensor, steps: int, side: int, pool: int = 2) -> torch.Tensor:
    """(B, steps*side*side, D) patch tokens -> (B, steps*(side/pool)^2, D), averaging pool x pool cells.
    Keeps where things are (an 8 x 8 grid) at a quarter of the tokens, so features fit on disk."""
    b, _, d = tokens.shape
    x = tokens.view(b * steps, side, side, d).permute(0, 3, 1, 2)
    x = nn.functional.avg_pool2d(x, pool)
    return x.flatten(2).transpose(1, 2).reshape(b, -1, d)


class VJEPA2ClipEncoder(nn.Module):
    """Frozen V-JEPA 2 fed [now, future] (clip_mode "2") or [now, now, future, future] ("4") as one
    video. Returns patch tokens pooled to an 8 x 8 grid per tubelet (2 frames make one tubelet)."""

    kind, tokens = "pair", True

    def __init__(self, clip_mode: str = "2"):
        super().__init__()
        from transformers import AutoModel

        self.net = AutoModel.from_pretrained(VJEPA2Encoder.MODEL_ID).eval()
        for p in self.net.parameters():
            p.requires_grad = False
        self.dim = self.net.config.hidden_size
        self.trainable = False
        self.clip_mode = clip_mode

    @torch.no_grad()
    def forward(self, now: torch.Tensor, fut: torch.Tensor) -> torch.Tensor:
        def prep(x):
            x = nn.functional.interpolate(x, size=256, mode="bilinear", antialias=True)
            return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)

        now, fut = prep(now), prep(fut)
        frames = [now, fut] if self.clip_mode == "2" else [now, now, fut, fut]
        clip = torch.stack(frames, dim=1)  # (B, T, 3, 256, 256)
        tokens = self.net(pixel_values_videos=clip, skip_predictor=True).last_hidden_state
        return pool_grid(tokens, steps=len(frames) // 2, side=16)


class DINOv2Encoder(nn.Module):
    """Frozen DINOv2 ViT-L on one image; patch tokens pooled to an 8 x 8 grid (CLS token dropped)."""

    MODEL_ID = "facebook/dinov2-large"
    kind, tokens = "frame", True

    def __init__(self):
        super().__init__()
        from transformers import AutoModel

        self.net = AutoModel.from_pretrained(self.MODEL_ID).eval()
        for p in self.net.parameters():
            p.requires_grad = False
        self.dim = self.net.config.hidden_size
        self.trainable = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.interpolate(x, size=224, mode="bilinear", antialias=True)
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        tokens = self.net(pixel_values=x).last_hidden_state[:, 1:]  # 16 x 16 patches of 14 px
        return pool_grid(tokens, steps=1, side=16)


class AttentiveProbe(nn.Module):
    """A few learned queries attend over the patch tokens; their outputs, joined, are the feature.
    Unlike an average, it can pick out where the gripper and the block are."""

    def __init__(self, dim: int, n_queries: int = 4, out_dim: int = 512, heads: int = 8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(n_queries * dim), nn.Linear(n_queries * dim, out_dim))
        self.dim = out_dim

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        t = self.norm(tokens.float())
        q = self.queries.unsqueeze(0).expand(t.shape[0], -1, -1)
        z, _ = self.attn(q, t, t, need_weights=False)
        return self.out(z.flatten(1))


ENCODERS = ["scratch", "imagenet", "vjepa2", "vjepa2_clip", "dinov2", "dinov2_joint"]
FROZEN = {"vjepa2", "vjepa2_clip", "dinov2", "dinov2_joint"}  # never trained; features can be cached


def backbone(name: str) -> str:
    """Encoders that run the same frozen network share it (and its cached features)."""
    return "dinov2" if name == "dinov2_joint" else name


def build_encoder(name: str, clip_mode: str = "2") -> nn.Module:
    if name == "scratch":
        return ResNetEncoder(pretrained=False)
    if name == "imagenet":
        return ResNetEncoder(pretrained=True)
    if name == "vjepa2":
        return VJEPA2Encoder()
    if name == "vjepa2_clip":
        return VJEPA2ClipEncoder(clip_mode)
    if name in ("dinov2", "dinov2_joint"):
        return DINOv2Encoder()
    raise ValueError(f"unknown encoder {name!r}; use one of {ENCODERS}")
