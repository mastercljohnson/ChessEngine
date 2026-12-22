"""Label sampled PGN positions with Stockfish's principal variation."""

from collections.abc import Sequence
from pathlib import Path

import chess
import chess.engine

from ..core.pgn import sampled_positions
from ..core.stockfish import stockfish_path
from .dataset import DATA_FORMAT, ControlLine, write_dataset


def label_games(
    paths: Sequence[Path], output: Path, *, executable: str | None, depth: int, horizon: int,
    per_game: int, min_ply: int, max_games: int | None, seed: int,
) -> tuple[int, int]:
    """Write a dataset to `output`; return the position count and how many have full lines."""
    if output.resolve() in {path.resolve() for path in paths}:
        raise ValueError("dataset output must not overwrite an input PGN")
    positions = sampled_positions(
        paths, per_game=per_game, min_ply=min_ply, max_games=max_games, seed=seed,
    )
    lines = []
    complete = 0
    with chess.engine.SimpleEngine.popen_uci(stockfish_path(executable), timeout=120) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        engine_name = engine.id.get("name", "Stockfish")
        print(f"{engine_name}: depth {depth}, target horizon {horizon} plies", flush=True)
        for game, board in positions:
            info = engine.analyse(
                board, chess.engine.Limit(depth=depth), game=game, info=chess.engine.INFO_PV,
            )
            pv = tuple(move.uci() for move in info.get("pv", [])[:horizon])
            lines.append(ControlLine(game, board.fen(), pv))
            complete += len(pv) == horizon
            if len(lines) % 100 == 0:
                print(f"Labeled {len(lines)} positions ({complete} full continuations)", flush=True)
    if not lines:
        raise ValueError("no positions sampled; supply longer PGNs or reduce --min-ply")
    metadata = {
        "format": DATA_FORMAT, "engine": engine_name, "depth": depth,
        "horizon": horizon, "seed": seed, "positions_per_game": per_game,
        "min_ply": min_ply, "max_games": max_games, "source_pgns": [str(path) for path in paths],
    }
    write_dataset(output, metadata, lines)
    return len(lines), complete
