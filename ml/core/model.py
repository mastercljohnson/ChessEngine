"""A small MLP that maps piece planes to board-sized output grids."""

from collections.abc import Sequence

import torch
from torch import nn

from .encoding import BOARD_SIZE, PIECE_PLANES, SQUARES


class BitboardMLP(nn.Module):
    """Map encoded piece planes to `output_channels` grids of raw scores."""

    def __init__(self, output_channels: int, hidden_sizes: Sequence[int] = (256, 128)) -> None:
        super().__init__()
        self.output_channels = output_channels
        layers = []
        width = len(PIECE_PLANES) * SQUARES
        for hidden in hidden_sizes:
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers.append(nn.Linear(width, output_channels * SQUARES))
        self.layers = nn.Sequential(*layers)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        """Accept [12, 8, 8] or [batch, 12, 8, 8]; return [batch, channels, 8, 8]."""
        if planes.ndim == 3:
            planes = planes.unsqueeze(0)
        if planes.ndim != 4 or planes.shape[1:] != (
            len(PIECE_PLANES),
            BOARD_SIZE,
            BOARD_SIZE,
        ):
            raise ValueError("expected [12, 8, 8] or [batch, 12, 8, 8] piece planes")

        scores = self.layers(planes.flatten(start_dim=1))
        return scores.reshape(
            planes.shape[0], self.output_channels, BOARD_SIZE, BOARD_SIZE
        )
