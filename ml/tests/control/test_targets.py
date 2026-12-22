import unittest

import chess
import torch

from ml.control.dataset import ControlLine
from ml.control.targets import grids_for_line
from ml.core.attacks import exact_attacks


class GridsForLineTests(unittest.TestCase):
    def test_future_grid_uses_each_board_after_its_move(self):
        board = chess.Board()
        board.push_uci("e2e4")
        line = ControlLine("game", board.fen(), ("e7e5", "g1f3", "c7c6", "f1b5", "d7d6"))
        inputs, targets, complete = grids_for_line(line, horizon=4)
        self.assertTrue(complete)
        self.assertEqual(tuple(inputs.shape), (12, 8, 8))
        self.assertEqual(inputs[0].flatten()[chess.E4].item(), 1)
        torch.testing.assert_close(targets[:2], exact_attacks(board))
        # White's e4 pawn attacks d5 throughout; Black starts contesting it after ...c6.
        self.assertEqual(targets[2].flatten()[chess.D5].item(), 0.5)
        # Black's e5 pawn attacks f4 on all four future boards but not on the input board.
        self.assertEqual(targets[1].flatten()[chess.F4].item(), 0)
        self.assertEqual(targets[2].flatten()[chess.F4].item(), -1)
        # ...d6 would contest e5, but that move is outside the horizon.
        self.assertEqual(targets[2].flatten()[chess.E5].item(), 0.75)

    def test_short_pv_has_empty_future_grid(self):
        short = ControlLine("game", chess.STARTING_FEN, ("e2e4",))
        _, target, complete = grids_for_line(short, horizon=4)
        self.assertFalse(complete)
        self.assertEqual(target[2].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
