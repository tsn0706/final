from __future__ import annotations

import torch
from torch import nn


class HeadtrisPolicyV3PlacementNet(nn.Module):
    def __init__(
        self,
        board_channels: int = 10,
        meta_dim: int = 58,
        placement_dim: int = 19,
        board_embedding_dim: int = 128,
        meta_embedding_dim: int = 64,
        placement_embedding_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.board_channels = board_channels
        self.meta_dim = meta_dim
        self.placement_dim = placement_dim
        self.board_embedding_dim = board_embedding_dim
        self.meta_embedding_dim = meta_embedding_dim
        self.placement_embedding_dim = placement_embedding_dim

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
            nn.Linear(96 * 10 * 2, board_embedding_dim),
            nn.ReLU(),
        )
        self.meta_net = nn.Sequential(
            nn.Linear(meta_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, meta_embedding_dim),
            nn.ReLU(),
        )
        self.placement_net = nn.Sequential(
            nn.Linear(placement_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, placement_embedding_dim),
            nn.ReLU(),
        )
        state_dim = board_embedding_dim + meta_embedding_dim
        self.scorer = nn.Sequential(
            nn.Linear(state_dim + placement_embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        board: torch.Tensor,
        meta: torch.Tensor,
        placements: torch.Tensor,
        placement_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        board_embedding = self.board_net(board)
        meta_embedding = self.meta_net(meta)
        state_embedding = torch.cat([board_embedding, meta_embedding], dim=1)

        batch, candidates, _ = placements.shape
        placement_embedding = self.placement_net(placements.reshape(batch * candidates, -1))
        placement_embedding = placement_embedding.reshape(batch, candidates, -1)
        state_repeated = state_embedding.unsqueeze(1).expand(-1, candidates, -1)
        fused = torch.cat([state_repeated, placement_embedding], dim=2)
        logits = self.scorer(fused).squeeze(2)

        if placement_masks is not None:
            logits = logits.masked_fill(placement_masks <= 0, -1e9)
        return logits
