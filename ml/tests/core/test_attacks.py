import unittest

import chess
import torch

from ml.core.attacks import exact_attacks


class ExactAttacksTests(unittest.TestCase):
    def test_exact_attacks_include_defended_and_pinned_pieces(self):
        board = chess.Board("k3r3/8/8/8/8/8/4N3/4K3 w - - 0 1")
        grids = exact_attacks(board)
        expected = torch.tensor([
            [float(board.is_attacked_by(color, square)) for square in chess.SQUARES]
            for color in (chess.WHITE, chess.BLACK)
        ]).reshape(2, 8, 8)
        torch.testing.assert_close(grids, expected)
        self.assertEqual(grids[0].flatten()[chess.F4].item(), 1)  # pinned White knight
        self.assertNotIn(chess.Move.from_uci("e2f4"), board.legal_moves)
        self.assertEqual(grids[0].flatten()[chess.E2].item(), 1)  # defended by the White king


if __name__ == "__main__":
    unittest.main()
