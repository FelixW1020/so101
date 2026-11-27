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
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ResNetEncoder(nn.Module):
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


def build_encoder(name: str) -> nn.Module:
    if name == "scratch":
        return ResNetEncoder(pretrained=False)
    if name == "imagenet":
        return ResNetEncoder(pretrained=True)
    if name == "vjepa2":
        return VJEPA2Encoder()
    raise ValueError(f"unknown encoder {name!r}; use scratch, imagenet or vjepa2")
