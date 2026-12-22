"""Grow a labeled dataset with positions from additional games, keeping its split."""

import random
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ..core.splits import placement, split_by_game
from .dataset import ControlLine, read_dataset, write_dataset


def expand_dataset(
    base: Path, extra: Path, output: Path, *, factor: int, heldout_fraction: float, seed: int,
) -> tuple[int, int]:
    """Keep the original split and add an exact multiple of games and positions to each side."""
    if factor < 2:
        raise ValueError("expansion factor must be at least two")
    if len({base.resolve(), extra.resolve(), output.resolve()}) != 3:
        raise ValueError("base, extra, and expanded datasets must use distinct paths")
    metadata, base_lines = read_dataset(base)
    extra_metadata, extra_lines = read_dataset(extra)
    for key in ("engine", "depth", "horizon"):
        if metadata.get(key) != extra_metadata.get(key):
            raise ValueError(f"datasets must use the same Stockfish {key}")
    train, heldout = split_by_game(
        base_lines, heldout_fraction=heldout_fraction, seed=seed,
        fixed_heldout_games=metadata.get("heldout_games"),
    )

    groups = new_positions_by_game(base_lines, extra_lines)
    rng = random.Random(seed)
    candidate_ids = sorted(groups)
    rng.shuffle(candidate_ids)
    partitions = (train, heldout)
    for quota, side in sorted(game_quotas(partitions, factor), reverse=True):
        game = next((game for game in candidate_ids if len(groups[game]) >= quota), None)
        if game is None:
            raise ValueError(
                f"not enough additional games with {quota} unique positions each; "
                "label more distinct PGN games or increase --positions-per-game"
            )
        candidate_ids.remove(game)
        partitions[side].extend(rng.sample(groups[game], quota))

    metadata.update({
        "heldout_games": sorted({line.game for line in heldout}), "expansion_factor": factor,
        "base_dataset": str(base), "extra_dataset": str(extra), "expansion_seed": seed,
    })
    write_dataset(output, metadata, [*train, *heldout])
    return len(train), len(heldout)


def new_positions_by_game(
    base_lines: Sequence[ControlLine], extra_lines: Sequence[ControlLine],
) -> dict[str, list[ControlLine]]:
    """Group extra positions by their original game ID, skipping placements seen before.

    Grouped lines get an `extra/` game prefix, repeated as needed to avoid base IDs.
    """
    base_ids = {line.game for line in base_lines}
    extra_ids = {line.game for line in extra_lines}
    prefix = "extra/"
    while any(prefix + game in base_ids for game in extra_ids):
        prefix += "extra/"

    seen = {placement(line.fen) for line in base_lines}
    groups = {}
    for line in extra_lines:
        key = placement(line.fen)
        if key not in seen:
            seen.add(key)
            groups.setdefault(line.game, []).append(replace(line, game=prefix + line.game))
    return groups


def game_quotas(
    partitions: Sequence[Sequence[ControlLine]], factor: int,
) -> list[tuple[int, int]]:
    """Return `(positions, partition index)` for each new game.

    Each partition gains `factor - 1` times its games and positions, spread as
    evenly as possible so a few long games cannot fill the quota.
    """
    slots = []
    for side, partition in enumerate(partitions):
        new_games = (factor - 1) * len({line.game for line in partition})
        new_positions = (factor - 1) * len(partition)
        per_game, remainder = divmod(new_positions, new_games)
        slots.extend((per_game + (i < remainder), side) for i in range(new_games))
    return slots
