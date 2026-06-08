from __future__ import annotations

import torch
from torch import nn


class HeadtrisImitationNet(nn.Module):
    def __init__(self, meta_dim: int, x_classes: int = 16):
        super().__init__()
        self.board_net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.meta_net = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(64 * 10 * 2 + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.hold_head = nn.Linear(128, 2)
        self.rotation_head = nn.Linear(128, 4)
        self.x_head = nn.Linear(128, x_classes)

    def forward(self, board: torch.Tensor, meta: torch.Tensor) -> dict[str, torch.Tensor]:
        board_features = self.board_net(board)
        meta_features = self.meta_net(meta)
        features = self.trunk(torch.cat([board_features, meta_features], dim=1))
        return {
            "hold": self.hold_head(features),
            "rotation": self.rotation_head(features),
            "x": self.x_head(features),
        }
