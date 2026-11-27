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
"""

from __future__ import annotations

import torch
import torch.nn as nn

from encoders import build_encoder


class IDM(nn.Module):
    def __init__(self, encoder: str, horizon: int, n_joints: int = 6, hidden: int = 512):
        super().__init__()
        self.encoder = build_encoder(encoder)
        self.horizon = horizon
        self.n_joints = n_joints
        d = self.encoder.dim
        self.head = nn.Sequential(
            nn.Linear(3 * d + n_joints, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, horizon * n_joints),
        )

    def forward(self, img_now: torch.Tensor, img_future: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Images (B,3,H,W) in [0,1]; state (B,6) normalized. Returns normalized actions (B,horizon,6)."""
        both = self.encoder(torch.cat([img_now, img_future]))  # one encoder pass for both frames
        f_now, f_future = both.chunk(2)
        x = torch.cat([f_now, f_future, f_future - f_now, state], dim=-1)
        return self.head(x).view(-1, self.horizon, self.n_joints)
