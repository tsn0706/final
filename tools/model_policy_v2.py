from __future__ import annotations

import torch
from torch import nn


class HeadtrisPolicyValueNetV2(nn.Module):
    def __init__(
        self,
        board_channels: int = 10,
        meta_dim: int = 58,
        x_classes: int = 16,
        trunk_type: str = "mlp",
        dropout: float = 0.1,
    ):
        super().__init__()
        if trunk_type != "mlp":
            raise ValueError("Policy v2 currently supports trunk_type='mlp'. Transformer trunk is reserved for v2.1.")
        self.board_channels = board_channels
        self.meta_dim = meta_dim
        self.x_classes = x_classes
        self.trunk_type = trunk_type

        self.board_net = nn.Sequential(
            nn.Conv2d(board_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.meta_net = nn.Sequential(
            nn.Linear(meta_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(96 * 10 * 2 + 128, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.hold_head = nn.Linear(256, 2)
        self.rotation_head = nn.Linear(256, 4)
        self.x_head = nn.Linear(256, x_classes)
        self.value_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, board: torch.Tensor, meta: torch.Tensor) -> dict[str, torch.Tensor]:
        board_features = self.board_net(board)
        meta_features = self.meta_net(meta)
        features = self.trunk(torch.cat([board_features, meta_features], dim=1))
        return {
            "hold": self.hold_head(features),
            "rotation": self.rotation_head(features),
            "x": self.x_head(features),
            "value": self.value_head(features).squeeze(1),
        }
