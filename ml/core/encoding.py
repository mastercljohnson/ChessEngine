"""Convert the engine's bitboard layout to model input."""

from collections.abc import Sequence
from operator import index

import chess
import torch


PIECE_PLANES = ("P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k")
BOARD_SIZE = 8
SQUARES = BOARD_SIZE * BOARD_SIZE


def encode_bitboards(bitboards: Sequence[int]) -> torch.Tensor:
    """Return float32 [piece, rank, file] planes, with a1 at [0, 0].

    Pass one unsigned 64-bit integer per piece in PIECE_PLANES order.
    """
    if len(bitboards) != len(PIECE_PLANES):
        raise ValueError(f"expected {len(PIECE_PLANES)} bitboards")

    values = []
    for bitboard in bitboards:
        mask = index(bitboard)
        if not 0 <= mask < 1 << SQUARES:
            raise ValueError("bitboards must fit in an unsigned 64-bit integer")
        # Decode before constructing a tensor so bit 63 never passes through int64.
        values.extend((mask >> square) & 1 for square in range(SQUARES))

    return torch.tensor(values, dtype=torch.float32).reshape(
        len(PIECE_PLANES), BOARD_SIZE, BOARD_SIZE
    )


def encode_board(board: chess.Board) -> torch.Tensor:
    """Encode a python-chess board with the same planes as `encode_bitboards`."""
    return encode_bitboards([
        board.pieces_mask(piece, color)
        for color in (chess.WHITE, chess.BLACK)
        for piece in chess.PIECE_TYPES
    ])
