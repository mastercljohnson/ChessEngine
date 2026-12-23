"""Batched on-policy self-play, critic probes, and paired policy evaluation."""

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import chess
import torch
from torch import nn

from ml.core.files import atomic_output

from .env import action_move, legal_actions, mating_actions, observe
from .model import Actor, SplitCritics, masked_policy, pad_actions, train_losses

CHECKPOINT_FORMAT = "chess-self-play-v1"


@dataclass(frozen=True)
class Settings:
    updates: int = 24
    games_per_update: int = 16
    max_plies: int = 120
    minibatch_size: int = 256
    learning_rate: float = 0.001

    def __post_init__(self) -> None:
        if min(self.updates, self.games_per_update, self.max_plies, self.minibatch_size) < 1:
            raise ValueError("update, game, ply and minibatch counts must be positive")
        if not 0 < self.learning_rate < float("inf"):
            raise ValueError("learning rate must be positive and finite")


@dataclass(frozen=True)
class Game:
    fen: str = chess.STARTING_FEN
    white: int = 0
    black: int = 0


@dataclass(frozen=True)
class Step:
    state: torch.Tensor
    legal: tuple[int, ...]
    slot: int
    mover: chess.Color


@dataclass
class Result:
    winner: chess.Color | None
    reason: str
    plies: int
    steps: list[Step]


def outcome_target(winner: chess.Color | None, mover: chess.Color) -> tuple[float, float]:
    return float(winner is not None and winner == mover), float(
        winner is not None and winner != mover
    )


@torch.no_grad()
def play(
    games: Sequence[Game],
    actors: Sequence[Actor | None],
    max_plies: int,
    seed: int,
    *,
    record: bool = True,
) -> list[Result]:
    """Play one batch with frozen actors; None denotes a uniform legal policy."""
    boards = [chess.Board(game.fen) for game in games]
    history: list[list[Step]] = [[] for _ in games]
    active = list(range(len(games)))
    finished: dict[int, Result] = {}
    # Keep random draws paired by ply and game slot despite early terminations.
    random_values = torch.rand((max_plies, len(games)), generator=torch.Generator().manual_seed(seed))
    for ply in range(max_plies + 1):
        groups: list[list[tuple[int, torch.Tensor | None, tuple[int, ...]]]] = [
            [] for _ in actors
        ]
        next_active = []
        for i in active:
            board = boards[i]
            outcome = board.outcome(claim_draw=False)
            if outcome is not None or ply == max_plies:
                reason = "cap" if outcome is None else outcome.termination.name.lower()
                finished[i] = Result(None if outcome is None else outcome.winner, reason, ply, history[i])
                continue
            actor_index = games[i].white if board.turn == chess.WHITE else games[i].black
            state = (
                observe(board, max_plies - ply, max_plies)
                if record or actors[actor_index] is not None else None
            )
            groups[actor_index].append((i, state, legal_actions(board)))
            next_active.append(i)
        if not next_active:
            break
        for actor, group in zip(actors, groups, strict=True):
            if not group:
                continue
            draws = random_values[ply, [i for i, _, _ in group]]
            if actor is None:
                slots = [int(u * len(legal)) for u, (_, _, legal) in zip(draws.tolist(), group, strict=True)]
            else:
                states = torch.stack([state for _, state, _ in group if state is not None])
                actions = pad_actions([legal for _, _, legal in group])
                cdf = masked_policy(actor(states), actions).exp().cumsum(dim=1)
                slots = (draws[:, None] >= cdf).sum(dim=1).tolist()
            for (i, state, legal), slot in zip(group, slots, strict=True):
                slot = min(slot, len(legal) - 1)  # Account for rounding at the end of the CDF.
                board = boards[i]
                if state is not None and record:
                    history[i].append(Step(state, legal, slot, board.turn))
                board.push(action_move(legal[slot]))
        active = next_active
    return [finished[i] for i in range(len(games))]


def outcome_counts(results: Sequence[Result]) -> dict[str, int]:
    return {
        "white_wins": sum(result.winner == chess.WHITE for result in results),
        "black_wins": sum(result.winner == chess.BLACK for result in results),
        "draws": sum(result.winner is None and result.reason != "cap" for result in results),
        "caps": sum(result.reason == "cap" for result in results),
    }


def examples(results: Sequence[Result]) -> tuple[list[Step], torch.Tensor, torch.Tensor]:
    steps = [step for result in results for step in result.steps]
    if not steps:
        raise ValueError("expected at least one move in the game batch")
    states = torch.stack([step.state for step in steps])
    targets = torch.tensor(
        [outcome_target(result.winner, step.mover) for result in results for step in result.steps],
        dtype=torch.float32,
    )
    return steps, states, targets


@torch.no_grad()
def probe_scores(
    critics: SplitCritics, states: torch.Tensor, targets: torch.Tensor
) -> dict[str, float]:
    predictions = torch.cat([critics(batch).sigmoid() for batch in states.split(512)])
    brier = (predictions - targets).square().mean(dim=0)
    signed_errors = (
        predictions[:, 0] - predictions[:, 1] - (targets[:, 0] - targets[:, 1])
    ).square()
    decisive = targets.sum(dim=1).bool()
    scores = {
        "win_brier": brier[0].item(),
        "loss_brier": brier[1].item(),
        "signed_mse": signed_errors.mean().item(),
    }
    if decisive.any():
        scores["decisive_signed_mse"] = signed_errors[decisive].mean().item()
    return scores


def train(
    layout: str,
    seed: int,
    settings: Settings,
    train_starts: Sequence[str],
    probe: tuple[torch.Tensor, torch.Tensor],
    progress: Callable[[dict], None] | None = None,
) -> tuple[Actor, SplitCritics, dict]:
    torch.manual_seed(seed)
    actor = Actor()
    critics = SplitCritics(layout)
    optimizer = torch.optim.Adam([*actor.parameters(), *critics.parameters()], lr=settings.learning_rate)
    rng = random.Random(seed)
    trace = [{"update": 0, "probe": probe_scores(critics, *probe)}]
    started = perf_counter()
    for update in range(1, settings.updates + 1):
        games = [
            Game() if (update + game) % 4 == 0 else Game(rng.choice(train_starts))
            for game in range(settings.games_per_update)
        ]
        played = play(games, (actor,), settings.max_plies, rng.randrange(2**63))
        steps, states, targets = examples(played)
        optimizer.zero_grad(set_to_none=True)
        actor_mean = critic_mean = 0.0
        # One optimizer step after all chunks keeps the batch on-policy.
        for offset in range(0, len(steps), settings.minibatch_size):
            batch = slice(offset, offset + settings.minibatch_size)
            chunk = steps[batch]
            actor_loss, critic_loss = train_losses(
                actor, critics, states[batch], pad_actions([step.legal for step in chunk]),
                torch.tensor([step.slot for step in chunk]), targets[batch],
            )
            if not torch.isfinite(actor_loss + critic_loss):
                raise FloatingPointError(f"non-finite loss: {layout}, seed {seed}, update {update}")
            weight = len(chunk) / len(steps)
            ((actor_loss + critic_loss) * weight).backward()
            actor_mean += actor_loss.item() * weight
            critic_mean += critic_loss.item() * weight
        optimizer.step()
        standard = [result for game, result in zip(games, played, strict=True) if game.fen == chess.STARTING_FEN]
        row = {
            "update": update,
            "positions": len(steps),
            "outcomes": outcome_counts(played),
            "standard_outcomes": outcome_counts(standard),
            "actor_loss": actor_mean,
            "critic_loss": critic_mean,
            "probe": probe_scores(critics, *probe),
        }
        trace.append(row)
        if progress is not None:
            progress(row)
    return actor, critics, {
        "layout": layout,
        "seed": seed,
        "settings": asdict(settings),
        "actor_parameters": parameter_count(actor),
        "critic_parameters": parameter_count(critics),
        "seconds": perf_counter() - started,
        "trace": trace,
    }


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def evaluate(
    actor: Actor, opponent: Actor | None, endgames: Sequence[str], max_plies: int, seed: int
) -> dict[str, dict[str, int]]:
    scores = {}
    for name, fens in (("endgames", endgames), ("standard", [chess.STARTING_FEN] * 4)):
        games = [Game(fen, 0, 1) if color else Game(fen, 1, 0) for fen in fens for color in chess.COLORS]
        results = play(games, (actor, opponent), max_plies, seed, record=False)
        counts = {"wins": 0, "losses": 0, "draws": 0, "caps": 0}
        for game, result in zip(games, results, strict=True):
            if result.reason == "cap":
                counts["caps"] += 1
            elif result.winner is None:
                counts["draws"] += 1
            else:
                actor_color = chess.WHITE if game.white == 0 else chess.BLACK
                counts["wins" if result.winner == actor_color else "losses"] += 1
        scores[name] = counts
    return scores


@torch.no_grad()
def mate_in_one_mass(actor: Actor, fens: Sequence[str], max_plies: int) -> float:
    """Mean probability assigned to immediate mating moves at held-out roots."""
    states, legal_rows, mate_rows = [], [], []
    for fen in fens:
        board = chess.Board(fen)
        states.append(observe(board, max_plies, max_plies))
        legal = legal_actions(board)
        legal_rows.append(legal)
        mate_rows.append(mating_actions(board, legal))
    actions = pad_actions(legal_rows)
    mate_mask = torch.zeros_like(actions, dtype=torch.bool)
    for i, row in enumerate(mate_rows):
        mate_mask[i, :len(row)] = torch.tensor(row)
    probabilities = masked_policy(actor(torch.stack(states)), actions).exp()
    return (probabilities * mate_mask).sum(dim=1).mean().item()


def save_checkpoint(
    path: Path, actor: Actor, critics: SplitCritics, seed: int, settings: Settings
) -> None:
    with atomic_output(path) as temporary:
        torch.save({
            "format": CHECKPOINT_FORMAT,
            "layout": critics.layout,
            "seed": seed,
            "settings": asdict(settings),
            "actor": actor.state_dict(),
            "critics": critics.state_dict(),
        }, temporary)


def load_checkpoint(path: Path) -> tuple[Actor, SplitCritics, Settings]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported self-play checkpoint format in {path}")
    actor, critics = Actor(), SplitCritics(data["layout"])
    actor.load_state_dict(data["actor"])
    critics.load_state_dict(data["critics"])
    return actor.eval(), critics.eval(), Settings(**data["settings"])


def write_json(path: Path, data: dict) -> None:
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
