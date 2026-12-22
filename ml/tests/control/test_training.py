import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import chess
import torch

from ml.control.dataset import DATA_FORMAT, ControlLine
from ml.control.model import CHECKPOINT_FORMAT, load_checkpoint
from ml.control.targets import grids_for_line
from ml.control.training import control_loss, train_model
from ml.core.pgn import sampled_positions
from ml.tests.fixtures import TWO_GAME_PGN


class ControlTrainingTests(unittest.TestCase):
    def test_short_pv_keeps_current_targets_but_masks_future_gradient(self):
        short = ControlLine("game", chess.STARTING_FEN, ("e2e4",))
        _, target, _ = grids_for_line(short, horizon=4)
        logits = torch.ones((2, 3, 8, 8), requires_grad=True)
        loss = control_loss(logits, target.repeat(2, 1, 1, 1), torch.tensor([False, True]), future_weight=1)
        loss.backward()
        self.assertEqual(logits.grad[0, 2].count_nonzero().item(), 0)
        self.assertEqual(logits.grad[1, 2].count_nonzero().item(), 64)
        self.assertGreater(logits.grad[0, :2].abs().sum().item(), 0)

    def test_sampling_and_training_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            pgn = Path(directory) / "games.pgn"
            pgn.write_text(TWO_GAME_PGN, encoding="utf-8")
            sampled = sampled_positions([pgn], per_game=3, min_ply=2, max_games=None, seed=42)
            lines = [
                asdict(ControlLine(game, board.fen(), (next(iter(board.legal_moves)).uci(),)))
                for game, board in sampled
            ]
            dataset = Path(directory) / "lines.jsonl"
            dataset.write_text(
                "\n".join(map(json.dumps, [{"format": DATA_FORMAT, "horizon": 1}, *lines])),
                encoding="utf-8",
            )
            output = Path(directory) / "model.pt"
            old_threads = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                with contextlib.redirect_stdout(io.StringIO()):
                    metrics = train_model(
                        dataset, output, attack_epochs=1, joint_epochs=1, batch_size=2,
                        learning_rate=0.001, future_weight=1, heldout_fraction=0.5, seed=42,
                    )
            finally:
                torch.set_num_threads(old_threads)
            model, checkpoint = load_checkpoint(output)
            self.assertEqual(checkpoint["format"], CHECKPOINT_FORMAT)
            self.assertTrue(checkpoint["future_trained"])
            self.assertEqual(checkpoint["metrics"], metrics)
            self.assertEqual(metrics["future_positions"], 3)
            self.assertGreaterEqual(metrics["future_mse"], 0)
            inputs, _, _ = grids_for_line(ControlLine("demo", chess.STARTING_FEN, ()), horizon=1)
            self.assertEqual(tuple(model(inputs).shape), (1, 3, 8, 8))


if __name__ == "__main__":
    unittest.main()
