import tempfile
import unittest
from pathlib import Path

import chess
import torch

from ml.experiments.self_play.env import (
    ACTION_SIZE, OBS_SIZE, action_id, action_move, legal_actions, observe, start_pools,
)
from ml.experiments.self_play.model import (
    Actor, SplitCritics, masked_policy, pad_actions, train_losses,
)
from ml.experiments.self_play.training import (
    Game, Settings, evaluate, examples, load_checkpoint, mate_in_one_mass, parameter_count, play,
    save_checkpoint, train,
)

MATE_IN_ONE = "7k/8/5KQ1/8/8/8/8/8 w - - 0 1"
BEFORE_FOOLS_MATE = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq e6 0 2"


class SelfPlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def test_move_ids_and_masks(self):
        positions = [
            (chess.STARTING_FEN, ("e2e4",), ("e2e5", "e1g1")),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", ("e8g8", "e8c8"), ("e8e6",)),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", ("e5d6",), ("e5f6",)),
            ("1r2k3/P7/8/8/8/8/7p/4K1R1 w - - 0 1",
             tuple(f"a7{square}{piece}" for square in ("a8", "b8") for piece in "qrbn"),
             ("a7a8",)),
            ("1r2k3/P7/8/8/8/8/7p/4K1R1 b - - 0 1",
             tuple(f"h2{square}{piece}" for square in ("h1", "g1") for piece in "qrbn"),
             ("h2h1",)),
        ]
        for fen, allowed, forbidden in positions:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                legal = legal_actions(board)
                self.assertEqual(len(legal), board.legal_moves.count())
                self.assertEqual({action_move(index) for index in legal}, set(board.legal_moves))
                for uci in allowed:
                    self.assertIn(action_id(chess.Move.from_uci(uci)), legal)
                for uci in forbidden:
                    self.assertNotIn(action_id(chess.Move.from_uci(uci)), legal)

    def test_mask_excludes_illegal_logits_and_padding_from_probabilities_and_gradients(self):
        actions = pad_actions([(5, 6), (7,)])
        logits = torch.full((2, ACTION_SIZE), 1e5)
        logits[0, 5:7] = logits[1, 7] = 0
        logits.requires_grad_()
        log_prob = masked_policy(logits, actions)
        torch.testing.assert_close(log_prob.exp(), torch.tensor([[0.5, 0.5], [1., 0.]]))
        (-log_prob[0, 0]).backward()
        self.assertEqual(logits.grad[0].count_nonzero().item(), 2)
        torch.testing.assert_close(logits.grad[0, 5:7], torch.tensor([-0.5, 0.5]))

    def test_rewards_for_both_movers_and_terminal_before_cap(self):
        actor = Actor()
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.zero_()
            actor.net[-1].bias[action_id(chess.Move.from_uci("g2g4"))] = 100
            actor.net[-1].bias[action_id(chess.Move.from_uci("d8h4"))] = 100
        [result] = play([Game(BEFORE_FOOLS_MATE)], (actor,), 2, 1)
        _, _, targets = examples([result])
        self.assertEqual((result.winner, result.reason, result.plies), (chess.BLACK, "checkmate", 2))
        torch.testing.assert_close(targets, torch.tensor([[0., 1.], [1., 0.]]))
        [cap] = play([Game(BEFORE_FOOLS_MATE)], (actor,), 1, 1)
        self.assertEqual(cap.reason, "cap")
        torch.testing.assert_close(examples([cap])[2], torch.zeros(1, 2))
        [draw] = play([Game("7k/8/5K2/8/8/8/8/8 w - - 0 1")], (actor,), 1, 1)
        self.assertEqual((draw.winner, draw.reason, draw.plies), (None, "insufficient_material", 0))

    def test_repetition_is_adjudicated_using_the_game_history(self):
        cycle = ["g1f3", "g8f6", "f3g1", "f6g8"]

        class RepeatingActor(Actor):
            def forward(self, states):
                ply = 16 - int(round(states[0, -1].item() * 16))
                logits = torch.zeros((len(states), ACTION_SIZE))
                logits[:, action_id(chess.Move.from_uci(cycle[ply % len(cycle)]))] = 100
                return logits

        [result] = play([Game()], (RepeatingActor(),), 16, 11)
        self.assertEqual((result.reason, result.plies), ("fivefold_repetition", 16))
        self.assertEqual(result.steps[4].state[-2].item(), 1)
        self.assertEqual(result.steps[0].state[-2].item(), 0)

    def test_observation_includes_rules_and_ply_budget(self):
        board = chess.Board("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 12 20")
        state = observe(board, 2, 5)
        self.assertEqual(state.shape, (OBS_SIZE,))
        torch.testing.assert_close(
            state[-10:], torch.tensor([1, 1, 1, 1, 1, 0.5, 0.75, 12 / 150, 0, 0.4]),
        )

    def test_mate_probability_only_counts_mating_legal_moves(self):
        actor = Actor()
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.zero_()
            actor.net[-1].bias[action_id(chess.Move.from_uci("g6g7"))] = 100
            actor.net[-1].bias[action_id(chess.Move.from_uci("e2e4"))] = 200
        self.assertAlmostEqual(mate_in_one_mass(actor, [MATE_IN_ONE], 10), 1.0)

    def test_critic_layouts_and_detached_baseline(self):
        shared, independent = SplitCritics("shared"), SplitCritics("independent")
        self.assertLess(abs(parameter_count(shared) - parameter_count(independent)), 100)
        actor = Actor()
        states = torch.ones(1, OBS_SIZE)
        for critics in (shared, independent):
            actor_loss, _ = train_losses(
                actor, critics, states, pad_actions([(1, 2)]), torch.tensor([0]),
                torch.tensor([[1., 0.]]),
            )
            actor_loss.backward()
            self.assertTrue(all(parameter.grad is None for parameter in critics.parameters()))
            self.assertGreater(actor.net[-1].bias.grad[1].abs().item(), 0)
        independent(states)[0, 0].backward()
        self.assertTrue(all(
            parameter.grad is None or parameter.grad.count_nonzero() == 0
            for parameter in independent.loss.parameters()
        ))

    def test_training_updates_and_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            for layout in ("shared", "independent"):
                with self.subTest(layout=layout):
                    torch.manual_seed(7)
                    initial_actor, initial_critics = Actor(), SplitCritics(layout)
                    states = observe(chess.Board(MATE_IN_ONE), 1, 1).unsqueeze(0)
                    settings = Settings(updates=2, games_per_update=8, max_plies=1, minibatch_size=4)
                    actor, critics, report = train(
                        layout, 7, settings, [MATE_IN_ONE], (states, torch.tensor([[1., 0.]])),
                    )
                    self.assertEqual(len(report["trace"]), 3)
                    self.assertFalse(torch.equal(actor.net[-1].bias, initial_actor.net[-1].bias))
                    self.assertFalse(torch.equal(critics(states), initial_critics(states)))
                    path = Path(directory) / f"{layout}.pt"
                    save_checkpoint(path, actor, critics, 7, settings)
                    saved_actor, saved_critics, saved_settings = load_checkpoint(path)
                    self.assertEqual(saved_settings, settings)
                    torch.testing.assert_close(saved_actor(states), actor(states))
                    torch.testing.assert_close(saved_critics(states), critics(states))
                    scores = evaluate(saved_actor, None, [MATE_IN_ONE], settings.max_plies, 7)
                    self.assertEqual(sum(scores["endgames"].values()), 2)

    def test_start_pools_are_disjoint_and_color_balanced(self):
        pools = start_pools()
        self.assertEqual(sum(map(len, pools)), len(set().union(*pools)))
        for pool in pools:
            for fen in pool:
                board = chess.Board(fen)
                self.assertTrue(board.is_valid())
                self.assertIn(board.mirror().fen(), pool)


if __name__ == "__main__":
    unittest.main()
