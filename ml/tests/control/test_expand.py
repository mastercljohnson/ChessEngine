import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import chess

from ml.control.dataset import DATA_FORMAT, ControlLine, read_dataset
from ml.control.expand import expand_dataset
from ml.core.splits import split_by_game


def game(game_id, moves):
    board = chess.Board()
    lines = []
    for uci in moves:
        board.push_uci(uci)
        lines.append(ControlLine(game_id, board.fen(), ()))
    return lines


class ExpandDatasetTests(unittest.TestCase):
    def test_expansion_preserves_both_splits_and_avoids_duplicate_positions(self):
        base_lines = game("1", ("e2e4", "e7e5")) + game("2", ("d2d4", "d7d5"))
        extra_lines = game("1", ("c2c4", "e7e5")) + game("2", ("g1f3", "g8f6"))
        extra_lines.append(base_lines[0])  # Same board in both input datasets.
        original_train, original_heldout = split_by_game(base_lines, heldout_fraction=0.5, seed=42)
        metadata = {"format": DATA_FORMAT, "engine": "Fixture", "depth": 12, "horizon": 4}
        with tempfile.TemporaryDirectory() as directory:
            base, extra, output = (Path(directory) / f"{name}.jsonl" for name in ("base", "extra", "grown"))
            for path, lines in ((base, base_lines), (extra, extra_lines)):
                rows = [metadata, *(asdict(line) for line in lines)]
                path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual(expand_dataset(base, extra, output, factor=2, heldout_fraction=0.5, seed=42), (4, 4))
            expanded, rows = read_dataset(output)
            train, heldout = split_by_game(
                rows, heldout_fraction=0.9, seed=123, fixed_heldout_games=expanded["heldout_games"],
            )
            self.assertEqual(train[:2], original_train)
            self.assertEqual(heldout[:2], original_heldout)
            self.assertEqual(len({line.fen.split()[0] for line in train + heldout}), 8)
            self.assertEqual(len({line.game for line in train}), 2)
            self.assertEqual(len({line.game for line in heldout}), 2)
            self.assertFalse({line.game for line in train} & {line.game for line in heldout})
            saved = output.read_text(encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not enough additional games"):
                expand_dataset(base, extra, output, factor=3, heldout_fraction=0.5, seed=42)
            self.assertEqual(output.read_text(encoding="utf-8"), saved)


if __name__ == "__main__":
    unittest.main()
