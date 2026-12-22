"""Sample distinct positions from PGN games."""

import random
from collections.abc import Iterator, Sequence
from pathlib import Path

import chess
import chess.pgn


def sampled_positions(
    paths: Sequence[Path], *, per_game: int, min_ply: int, max_games: int | None, seed: int
) -> Iterator[tuple[str, chess.Board]]:
    """Yield `(game_id, board)` for up to `per_game` random positions per game.

    Game IDs are `"<file number>:<game number>"`, both counting from 1. A piece
    placement is yielded at most once across all files.
    """
    rng = random.Random(seed)
    seen = set()
    game_count = 0
    for file_id, path in enumerate(paths, 1):
        with path.open(encoding="utf-8-sig") as file:
            game_id = 0
            while max_games is None or game_count < max_games:
                game = chess.pgn.read_game(file)
                if game is None:
                    break
                game_id += 1
                game_count += 1
                where = f"{path}, game {game_id}"
                if game.errors:
                    raise ValueError(f"{where}: {game.errors[0]}")
                board = game.board()
                if type(board) is not chess.Board or board.chess960 or not board.is_valid():
                    raise ValueError(f"{where}: expected a valid standard chess game")
                moves = list(game.mainline_moves())
                candidates = []
                for offset, move in enumerate(moves):
                    if board.ply() >= min_ply and not board.is_game_over():
                        placement = board.board_fen()
                        if placement not in seen:
                            candidates.append((offset, placement))
                    board.push(move)
                rng.shuffle(candidates)
                selected = set()
                for offset, placement in candidates:
                    if placement not in seen:
                        seen.add(placement)
                        selected.add(offset)
                    if len(selected) == per_game:
                        break
                if selected:
                    board = game.board()
                    for offset, move in enumerate(moves[: max(selected) + 1]):
                        if offset in selected:
                            yield f"{file_id}:{game_id}", board.copy()
                        board.push(move)
            if max_games is not None and game_count >= max_games:
                return
