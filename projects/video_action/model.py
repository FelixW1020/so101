"""The inverse dynamics model (IDM).

Given where the arm is now, what the scene looks like now, and what it should look like
`gap_s` later, predict the actions that get from one to the other.

This is the "video -> action" half of a video-action model like Rhoda's: a video model
imagines the next half second, and an IDM turns that imagined future into motor commands.

    img_now ----> encoder --> f_now ----.
                                         \
    img_future -> encoder --> f_future ---+--> MLP --> (horizon x 6) actions
                                         /
    joint state (6) ----------------------'

The difference f_future - f_now is also fed in: it directly encodes "what changed".

Encoders that return patch tokens (vjepa2_clip, dinov2) go through a small attentive probe first.
A "pair" encoder (vjepa2_clip) sees both frames as one clip, so it gives one feature, not two:

    [img_now, img_future] -> encoder -> tokens -> probe -> z --+--> MLP --> actions
    joint state (6) -------------------------------------------'

The model can also start from features computed earlier (cache_features.py): `features()` is the
frozen part, `head_from_features()` is everything that's trained.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from encoders import AttentiveProbe, build_encoder


class IDM(nn.Module):
    def __init__(self, encoder: str, horizon: int, n_joints: int = 6, hidden: int = 512,
                 clip_mode: str = "2", build_backbone: bool = True):
        """build_backbone=False skips loading the frozen encoder (training from cached features)."""
        super().__init__()
        self.encoder = build_encoder(encoder, clip_mode) if build_backbone else None
        kinds = {"vjepa2_clip": ("pair", True), "dinov2": ("frame", True)}
        self.kind, self.uses_tokens = kinds.get(encoder, ("frame", False))
        self.horizon = horizon
        self.n_joints = n_joints
        token_dim = 1024  # ViT-L
        self.probe = AttentiveProbe(token_dim) if self.uses_tokens else None
        if self.uses_tokens:
            d = self.probe.dim
        else:
            d = self.encoder.dim if self.encoder is not None else token_dim
        n_in = d + n_joints if self.kind == "pair" else 3 * d + n_joints
        self.head = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, horizon * n_joints),
        )

    def features(self, img_now: torch.Tensor, img_future: torch.Tensor) -> dict[str, torch.Tensor]:
        """The encoder's output: {"pair": tokens} or {"now": ..., "future": ...} (vectors or tokens)."""
        if self.kind == "pair":
            return {"pair": self.encoder(img_now, img_future)}
        both = self.encoder(torch.cat([img_now, img_future]))  # one encoder pass for both frames
        f_now, f_future = both.chunk(2)
        return {"now": f_now, "future": f_future}

    def head_from_features(self, feats: dict[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        if self.kind == "pair":
            x = torch.cat([self.probe(feats["pair"]), state], dim=-1)
        else:
            f_now, f_future = feats["now"], feats["future"]
            if self.uses_tokens:
                f_now, f_future = self.probe(torch.cat([f_now, f_future])).chunk(2)
            elif f_now.dim() == 3:  # cached unpooled tokens for the mean-pooled vjepa2
                f_now, f_future = f_now.float().mean(1), f_future.float().mean(1)
            x = torch.cat([f_now, f_future, f_future - f_now, state], dim=-1)
        return self.head(x).view(-1, self.horizon, self.n_joints)

    def forward(self, img_now: torch.Tensor, img_future: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Images (B,3,H,W) in [0,1]; state (B,6) normalized. Returns normalized actions (B,horizon,6)."""
        return self.head_from_features(self.features(img_now, img_future), state)

    def trained_state(self) -> dict:
        """What a checkpoint must hold: the head, the probe, and the encoder if it was trained."""
        enc = self.encoder
        return {"head": self.head.state_dict(),
                "probe": self.probe.state_dict() if self.probe is not None else None,
                "encoder": enc.state_dict() if enc is not None and enc.trainable else None}
