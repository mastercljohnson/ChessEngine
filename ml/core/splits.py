"""Deduplicate positions and split them into train and held-out sets by game."""

import random
from collections.abc import Sequence
from typing import Protocol, TypeVar


class GamePosition(Protocol):
    @property
    def game(self) -> str: ...

    @property
    def fen(self) -> str: ...


Position = TypeVar("Position", bound=GamePosition)


def placement(fen: str) -> str:
    """The piece-placement field of a FEN, which is all the piece planes encode."""
    return fen.split()[0]


def split_by_game(
    positions: Sequence[Position], *, heldout_fraction: float, seed: int,
    fixed_heldout_games: Sequence[str] | None = None,
) -> tuple[list[Position], list[Position]]:
    """Keep the first position for each placement and hold out whole games.

    Pass `fixed_heldout_games` to reuse a saved split instead of drawing one.
    """
    # The model sees only the placement, so clocks/turn/rights cannot distinguish duplicate inputs.
    unique = {}
    heldout_games = set()
    if fixed_heldout_games is not None:
        if not isinstance(fixed_heldout_games, (list, tuple)) or not all(
            isinstance(game, str) for game in fixed_heldout_games
        ):
            raise ValueError("fixed held-out games must be a list of game IDs")
        heldout_games = set(fixed_heldout_games)
        if not heldout_games or not heldout_games <= {position.game for position in positions}:
            raise ValueError("fixed held-out games must be present in the dataset")
    for position in positions:
        previous = unique.setdefault(placement(position.fen), position)
        if (previous.game in heldout_games) != (position.game in heldout_games):
            raise ValueError("duplicate piece placement crosses the fixed train/held-out split")
    games = sorted({position.game for position in unique.values()})
    if len(games) < 2:
        raise ValueError("need unique positions from at least two PGN games for a held-out split")
    if fixed_heldout_games is None:
        random.Random(seed).shuffle(games)
        count = min(len(games) - 1, max(1, round(heldout_fraction * len(games))))
        heldout_games = set(games[:count])
    train, heldout = [], []
    for position in unique.values():
        (heldout if position.game in heldout_games else train).append(position)
    if not train or not heldout:
        raise ValueError("need positions on both sides of the train/held-out split")
    return train, heldout
