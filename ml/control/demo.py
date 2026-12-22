"""Print the model's grids for one position, optionally using a trained checkpoint."""

from pathlib import Path

import chess
import torch

from ..core.display import print_grid
from ..core.encoding import encode_bitboards, encode_board
from .model import OUTPUT_CHANNELS, load_checkpoint, new_model


# 6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1
DEMO_BITBOARDS = (
    0b111 << 13,  # White pawns f2, g2, h2
    0,
    0,
    1 << 4,       # White rook e1
    0,
    1 << 6,       # White king g1
    0b111 << 53,  # Black pawns f7, g7, h7
    0,
    0,
    0,
    0,
    1 << 62,      # Black king g8
)


def show_predictions(checkpoint_path: Path | None, fen: str | None) -> None:
    """Print each output grid for `fen`, or the fixed demo position if `fen` is None."""
    if checkpoint_path:
        model, checkpoint = load_checkpoint(checkpoint_path)
    else:
        torch.manual_seed(0)
        model, checkpoint = new_model().eval(), None
    if fen:
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("invalid board in --fen")
        planes = encode_board(board)
    else:
        planes = encode_bitboards(DEMO_BITBOARDS)

    with torch.inference_mode():
        scores = model(planes)[0]
    if checkpoint is None:
        print("Untrained outputs (raw scores, not chess predictions or centipawns).")
        grids = list(zip(OUTPUT_CHANNELS, scores.tolist()))
    else:
        grids = list(zip(
            ("White attack probability", "Black attack probability"), scores[:2].sigmoid().tolist(),
        ))
        if checkpoint["future_trained"]:
            horizon = checkpoint["teacher"]["horizon"]
            grids.append((f"Signed future control over {horizon} plies (White minus Black)", scores[2].tolist()))
        else:
            print("Attack-only checkpoint: the third grid was not trained.")
    for label, grid in grids:
        print_grid(label, grid)
