import unittest
from typing import NamedTuple

import chess

from ml.core.splits import split_by_game


class Position(NamedTuple):
    game: str
    fen: str


class SplitByGameTests(unittest.TestCase):
    def test_split_deduplicates_placements_not_just_fen(self):
        initial = chess.Board()
        after_e4 = chess.Board()
        after_e4.push_uci("e2e4")
        positions = [
            Position("a", initial.fen()),
            Position("b", initial.fen().replace(" w ", " b ")),
            Position("b", after_e4.fen()),
        ]
        train, heldout = split_by_game(positions, heldout_fraction=0.5, seed=42)
        self.assertEqual(len(train) + len(heldout), 2)
        self.assertNotEqual(train[0].game, heldout[0].game)
        self.assertNotEqual(train[0].fen.split()[0], heldout[0].fen.split()[0])


if __name__ == "__main__":
    unittest.main()
