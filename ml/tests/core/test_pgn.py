import tempfile
import unittest
from pathlib import Path

from ml.core.pgn import sampled_positions
from ml.tests.fixtures import TWO_GAME_PGN


class SampledPositionsTests(unittest.TestCase):
    def test_samples_distinct_positions_per_game(self):
        with tempfile.TemporaryDirectory() as directory:
            pgn = Path(directory) / "games.pgn"
            pgn.write_text(TWO_GAME_PGN, encoding="utf-8")
            sampled = list(sampled_positions([pgn], per_game=3, min_ply=2, max_games=None, seed=42))
        self.assertEqual(len(sampled), 6)
        self.assertEqual({game for game, _ in sampled}, {"1:1", "1:2"})
        self.assertTrue(all(board.ply() >= 2 and board.move_stack for _, board in sampled))
        self.assertEqual(len({board.board_fen() for _, board in sampled}), 6)


if __name__ == "__main__":
    unittest.main()
