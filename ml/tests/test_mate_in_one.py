import tempfile
import unittest
from pathlib import Path

import chess
import torch

from ml.experiments.mate_in_one.__main__ import (
    FORMAT, fit, label, load_actor, mate_log_mass, metrics, save_actor,
)
from ml.experiments.mate_in_one.dataset import (
    FAMILIES, FOCUS_FAMILIES, dataset, orientations, position_split, symmetry_key,
)
from ml.experiments.self_play.env import action_id, legal_actions, mating_actions
from ml.experiments.self_play.model import ACTOR_WIDTHS, Actor
from ml.experiments.self_play.training import mate_in_one_mass

MATE_IN_ONE = "7k/8/5KQ1/8/8/8/8/8 w - - 0 1"


class MateInOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def test_exact_mate_labels_restore_the_board(self):
        board = chess.Board(MATE_IN_ONE)
        legal = legal_actions(board)
        mates = mating_actions(board, legal)
        self.assertIn(action_id(chess.Move.from_uci("g6g7")), {
            index for index, is_mate in zip(legal, mates, strict=True) if is_mate
        })
        self.assertEqual(board.fen(), MATE_IN_ONE)
        self.assertEqual(len(board.move_stack), 0)
        self.assertEqual(label([MATE_IN_ONE]).mates[0].tolist(), list(mates))
        with self.assertRaisesRegex(ValueError, "expected a mate in one"):
            label([chess.STARTING_FEN])

    def test_loss_credits_every_mating_action(self):
        log_probs = torch.tensor([[0.2, 0.1, 0.7, 0.0]]).log()
        masks = torch.tensor([[True, True, False, False]])
        torch.testing.assert_close(mate_log_mass(log_probs, masks).exp(), torch.tensor([0.3]))

    def test_symmetry_split_preserves_held_out_roots_without_leakage(self):
        raw, test = position_split(False)
        augmented, same_test = position_split(True)
        self.assertEqual(test, same_test)
        self.assertTrue(set(raw) < set(augmented))
        keys = {symmetry_key(fen) for fen in raw}
        self.assertEqual(keys, {symmetry_key(fen) for fen in augmented})
        self.assertTrue(keys.isdisjoint(symmetry_key(fen) for fen in test))
        self.assertEqual(len(augmented), len(set(augmented)))
        board = chess.Board(MATE_IN_ONE)
        self.assertEqual(len({
            symmetry_key(item.fen()) for view in orientations(board) for item in (view, view.mirror())
        }), 1)

    def test_pawn_positions_only_augment_with_rule_preserving_symmetries(self):
        board = chess.Board("7k/4P3/5KQ1/8/8/8/8/8 w - - 0 1")
        views = tuple(orientations(board))
        self.assertEqual(len(views), 2)
        self.assertEqual(views[1].pieces(chess.PAWN, chess.WHITE), chess.SquareSet(chess.BB_D7))
        self.assertEqual(len({
            symmetry_key(item.fen()) for view in views for item in (view, view.mirror())
        }), 1)
        counts = [
            sum(mating_actions(view, legal_actions(view)))
            for view in views
        ]
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[0], counts[1])

    def test_diverse_positions_are_valid_balanced_and_disjoint(self):
        data = dataset(diverse=True, augment=True, train_groups=4, held_out_groups=2, extra_groups=0)
        self.assertEqual(set(data.held_out), set(FAMILIES))
        self.assertEqual(len(data.train), sum(data.train_by_family.values()))
        self.assertEqual(len(data.train), len(set(data.train)))
        train_keys = {symmetry_key(fen) for fen in data.train}
        held_out_keys = {symmetry_key(fen) for fen in data.legacy}
        for name, fens in data.held_out.items():
            with self.subTest(family=name):
                self.assertEqual(len(fens), 4)
                self.assertTrue(all(chess.Board(fen).mirror().fen() in fens for fen in fens))
                keys = {symmetry_key(fen) for fen in fens}
                self.assertEqual(len(keys), 2)
                self.assertTrue(keys.isdisjoint(held_out_keys))
                held_out_keys.update(keys)
        self.assertTrue(train_keys.isdisjoint(held_out_keys))
        for fen in (*data.train, *(fen for family in data.held_out.values() for fen in family)):
            board = chess.Board(fen)
            self.assertTrue(board.is_valid(), fen)
            legal = legal_actions(board)
            self.assertTrue(0 < sum(mating_actions(board, legal)) < len(legal), fen)

    def test_expansion_adds_distinct_groups_without_changing_either_test_set(self):
        settings = {"diverse": True, "augment": False, "train_groups": 4, "held_out_groups": 2}
        base = dataset(**settings, extra_groups=0)
        first_expansion = dataset(**settings, extra_groups=1)
        expanded = dataset(**settings, extra_groups=2)
        self.assertEqual(expanded.held_out, base.held_out)
        self.assertEqual(expanded.legacy, base.legacy)
        self.assertTrue(set(base.train) < set(first_expansion.train) < set(expanded.train))
        expected = {family: 4 if family in FOCUS_FAMILIES else 2 for family in FAMILIES}
        self.assertEqual(expanded.extra_groups_by_family, expected)
        added = set(expanded.train) - set(base.train)
        self.assertEqual(len(added), 2 * sum(expected.values()))
        new_keys = {symmetry_key(fen) for fen in added}
        self.assertEqual(len(new_keys), sum(expected.values()))
        old_positions = (*base.train, *base.legacy, *(fen for group in base.held_out.values() for fen in group))
        self.assertTrue(new_keys.isdisjoint(symmetry_key(fen) for fen in old_positions))
        for fen in added:
            board = chess.Board(fen)
            self.assertTrue(board.is_valid(), fen)
            legal = legal_actions(board)
            self.assertTrue(0 < sum(mating_actions(board, legal)) < len(legal), fen)

    def test_same_actor_can_fit_a_small_training_set(self):
        fens = [MATE_IN_ONE, chess.Board(MATE_IN_ONE).mirror().fen()]
        examples = label(fens)
        uniform_actor = Actor()
        with torch.no_grad():
            for parameter in uniform_actor.parameters():
                parameter.zero_()
        self.assertAlmostEqual(
            metrics(uniform_actor, examples)["uniform_mate_mass"],
            mate_in_one_mass(uniform_actor, fens, 120),
        )
        actor, trace = fit(examples, examples, seed=11, updates=32, batch_size=2, learning_rate=0.01)
        self.assertGreater(trace[-1]["train"]["mate_mass"], 0.9)
        self.assertEqual(trace[-1]["train"]["top1_mate_rate"], 1.0)
        self.assertAlmostEqual(
            trace[-1]["held_out"]["mate_mass"], mate_in_one_mass(actor, fens, 120),
        )

    def test_wide_actor_training_and_checkpoint_compatibility(self):
        examples = label([MATE_IN_ONE])
        widths = (256, 128)
        actor, trace = fit(
            examples, examples, seed=11, updates=32, batch_size=1, learning_rate=0.01,
            actor_widths=widths,
        )
        self.assertEqual(actor.widths, widths)
        self.assertEqual((actor.net[0].out_features, actor.net[2].out_features), widths)
        self.assertGreater(trace[-1]["train"]["mate_mass"], 0.9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actor.pt"
            save_actor(path, actor, 11)
            saved_actor = load_actor(path)
            self.assertEqual(saved_actor.widths, widths)
            torch.testing.assert_close(saved_actor(examples.states), actor(examples.states))

            old_actor = Actor()
            torch.save({"format": FORMAT, "actor": old_actor.state_dict(), "seed": 11}, path)
            legacy = load_actor(path)
            self.assertEqual(legacy.widths, ACTOR_WIDTHS)
            torch.testing.assert_close(legacy(examples.states), old_actor(examples.states))


if __name__ == "__main__":
    unittest.main()
