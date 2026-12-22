"""Exact attack grids computed from a board."""

import chess
import torch

from .encoding import BOARD_SIZE


def exact_attacks(board: chess.Board) -> torch.Tensor:
    """Binary [2, 8, 8] White/Black attack grids, not legal destinations."""
    masks = []
    for color in (chess.WHITE, chess.BLACK):
        mask = 0
        for square in chess.scan_forward(board.occupied_co[color]):
            mask |= board.attacks_mask(square)
        masks.append(mask)
    attacks = [[float(bool(mask & bit)) for bit in chess.BB_SQUARES] for mask in masks]
    return torch.tensor(attacks, dtype=torch.float32).reshape(2, BOARD_SIZE, BOARD_SIZE)
