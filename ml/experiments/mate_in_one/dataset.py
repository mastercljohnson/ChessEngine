"""Reproducible, symmetry-disjoint mate-in-one datasets."""

import random
from collections.abc import Iterator
from dataclasses import dataclass

import chess

from ml.experiments.self_play.env import legal_actions, mating_actions, start_pools

TRAIN_GROUPS = 128
HELD_OUT_GROUPS = 32
DATASET_SEED = 945031
EXTRA_GROUPS = 256
EXPANSION_SEED = 791052
FOCUS_FAMILIES = frozenset({"opposing_material", "pawn_positions"})

# Material after the kings, uppercase for the mating side. The defending
# king begins mostly near an edge, but the mixed families can also mate inside.
FAMILIES = {
    "queen_endgames": ("Qn", "Qb", "Qp", "QP", "QPp"),
    "rook_endgames": ("Rn", "Rb", "Rp", "RP", "RPp"),
    "heavy_piece_pairs": ("RR", "QR"),
    "minor_piece_support": ("RB", "RN", "QB", "QN"),
    "opposing_material": ("QRn", "QNb", "RRb", "QRbn", "QRrr", "QRBnr", "RBNn"),
    "pawn_positions": ("QPPbp", "RPPnp", "QRPNpp", "RBPPrpp", "QRPNbpp", "QPPPbppp"),
}
EDGE = tuple(square for square in chess.SQUARES if
             chess.square_file(square) in (0, 7) or chess.square_rank(square) in (0, 7))


def orientations(board: chess.Board) -> Iterator[chess.Board]:
    """Orientations that preserve the rules on these positions with no castling rights."""
    yield board
    yield board.transform(chess.flip_horizontal)
    if board.pawns:
        # A rank flip or a quarter turn would change the pawns' legal moves.
        return
    yield board.transform(chess.flip_vertical)
    yield board.transform(chess.flip_horizontal).transform(chess.flip_vertical)
    diagonal = board.transform(chess.flip_diagonal)
    yield diagonal
    yield diagonal.transform(chess.flip_horizontal)
    yield diagonal.transform(chess.flip_vertical)
    yield diagonal.transform(chess.flip_horizontal).transform(chess.flip_vertical)


def symmetry_key(fen: str) -> str:
    board = chess.Board(fen)
    if board.turn == chess.BLACK:
        board = board.mirror()
    return min(view.board_fen() for view in orientations(board))


def augment_training(fens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(view.fen() for fen in fens for view in orientations(chess.Board(fen))))


def position_split(augment: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The original experiment, with the original split and ordering."""
    source, _, held_out = start_pools()
    test_keys = {symmetry_key(fen) for fen in held_out}
    train = tuple(fen for fen in source if symmetry_key(fen) not in test_keys)
    return augment_training(train) if augment else train, held_out


@dataclass(frozen=True)
class Dataset:
    train: tuple[str, ...]
    legacy: tuple[str, ...]
    held_out: dict[str, tuple[str, ...]]
    train_by_family: dict[str, int]
    extra_groups_by_family: dict[str, int]


def candidate(rng: random.Random, material: str) -> chess.Board:
    board = chess.Board.empty()
    king = rng.choice(EDGE) if rng.random() < 0.75 else rng.randrange(64)
    board.set_piece_at(king, chess.Piece(chess.KING, chess.BLACK))
    available = [square for square in chess.SQUARES if square != king]
    # Place the pawns first; they can only occupy the middle six ranks.
    for symbol in sorted("K" + material, key=lambda symbol: symbol.lower() != "p"):
        squares = available if symbol.lower() != "p" else [s for s in available if 8 <= s < 56]
        square = rng.choice(squares)
        available.remove(square)
        board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    return board


def generate(
    materials: tuple[str, ...], count: int, seen: set[str], rng: random.Random,
) -> tuple[tuple[str, str], ...]:
    pairs = []
    for _ in range(count * 1200):
        board = candidate(rng, rng.choice(materials))
        if not board.is_valid():
            continue
        mates = mating_actions(board, legal_actions(board))
        # Require both a correct move and a distractor.
        if not any(mates) or all(mates):
            continue
        fen = board.fen()
        key = symmetry_key(fen)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((fen, board.mirror().fen()))
        if len(pairs) == count:
            return tuple(pairs)
    raise RuntimeError(f"generated only {len(pairs)} of {count} mate positions for {materials}")


def dataset(
    *,
    diverse: bool,
    augment: bool,
    train_groups: int = TRAIN_GROUPS,
    held_out_groups: int = HELD_OUT_GROUPS,
    extra_groups: int | None = None,
) -> Dataset:
    if extra_groups is None:
        extra_groups = EXTRA_GROUPS if diverse else 0
    if extra_groups < 0 or (extra_groups and not diverse):
        raise ValueError("additional groups must be nonnegative and require the diverse dataset")
    original_train, legacy = position_split(False)
    groups = {"legacy": original_train}
    held_out = {}
    additions = {}
    if diverse:
        if min(train_groups, held_out_groups) < 1:
            raise ValueError("dataset group counts must be positive")
        # Reserve all old positions before generating anything new. Every new
        # symmetry group is allocated to one split only, even across families.
        seen = {symmetry_key(fen) for fen in (*original_train, *legacy)}
        rng = random.Random(DATASET_SEED)
        for family, materials in FAMILIES.items():
            pairs = generate(materials, train_groups + held_out_groups, seen, rng)
            groups[family] = tuple(fen for pair in pairs[:train_groups] for fen in pair)
            held_out[family] = tuple(fen for pair in pairs[train_groups:] for fen in pair)
        # Freeze the original split before extending any family. The extra RNG
        # streams cannot change either evaluation set or the original training rows.
        if extra_groups:
            for index, (family, materials) in enumerate(FAMILIES.items()):
                count = extra_groups * (2 if family in FOCUS_FAMILIES else 1)
                pairs = generate(materials, count, seen, random.Random(EXPANSION_SEED + index))
                groups[family] += tuple(fen for pair in pairs for fen in pair)
                additions[family] = count
    if augment:
        groups = {name: augment_training(fens) for name, fens in groups.items()}
    return Dataset(
        tuple(fen for group in groups.values() for fen in group),
        legacy,
        held_out,
        {name: len(group) for name, group in groups.items()},
        additions,
    )
