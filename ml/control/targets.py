"""Turn a dataset line into model input and the three target grids."""

import chess
import torch
from torch.utils.data import TensorDataset

from ..core.attacks import exact_attacks
from ..core.encoding import encode_board
from .dataset import ControlLine


def grids_for_line(line: ControlLine, horizon: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Return model input, three targets, and whether future supervision exists."""
    board = chess.Board(line.fen)
    if not board.is_valid():
        raise ValueError(f"{line.game}: invalid board: {line.fen}")
    inputs = encode_board(board)
    current = exact_attacks(board)
    future = torch.zeros_like(current[0])
    for uci in line.pv[:horizon]:
        move = board.parse_uci(uci)
        if not move:
            raise ValueError(f"{line.game}: null move in Stockfish continuation")
        board.push(move)
        white, black = exact_attacks(board)
        future += white - black
    complete = len(line.pv) >= horizon
    if complete:
        future /= horizon
    else:
        future.zero_()  # Placeholder only; the trainer masks this example for channel 3.
    return inputs, torch.cat((current, future.unsqueeze(0)), dim=0), complete


def tensor_dataset(lines: list[ControlLine], horizon: int) -> TensorDataset:
    """Stack `(inputs, targets, complete)` for every line."""
    inputs, targets, complete = zip(*(grids_for_line(line, horizon) for line in lines))
    return TensorDataset(torch.stack(inputs), torch.stack(targets), torch.tensor(complete))
