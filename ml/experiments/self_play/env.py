"""Standard chess observations, fixed move IDs, and starting positions."""

import random
from collections.abc import Sequence

import chess
import torch

from ml.core.encoding import PIECE_PLANES, SQUARES, encode_board

OBS_SIZE = len(PIECE_PLANES) * SQUARES + 10
BASE_ACTIONS = SQUARES**2
PROMOTIONS = tuple(
    chess.Move(source, target, promotion=piece)
    for ranks in ((6, 7), (1, 0))
    for source in chess.SquareSet(chess.BB_RANKS[ranks[0]])
    for target in chess.SquareSet(chess.BB_RANKS[ranks[1]])
    if abs(chess.square_file(source) - chess.square_file(target)) <= 1
    for piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
)
PROMOTION_IDS = {move: BASE_ACTIONS + i for i, move in enumerate(PROMOTIONS)}
ACTION_SIZE = BASE_ACTIONS + len(PROMOTIONS)


def action_id(move: chess.Move) -> int:
    if move.promotion is not None:
        return PROMOTION_IDS[move]
    return move.from_square * SQUARES + move.to_square


def action_move(index: int) -> chess.Move:
    if not 0 <= index < ACTION_SIZE:
        raise ValueError(f"invalid action ID: {index}")
    if index >= BASE_ACTIONS:
        return PROMOTIONS[index - BASE_ACTIONS]
    return chess.Move(*divmod(index, SQUARES))


def legal_actions(board: chess.Board) -> tuple[int, ...]:
    return tuple(sorted(action_id(move) for move in board.legal_moves))


def mating_actions(board: chess.Board, actions: Sequence[int]) -> tuple[bool, ...]:
    """Mark which of the supplied legal action IDs deliver immediate checkmate."""
    mating = []
    for action in actions:
        board.push(action_move(action))
        mating.append(board.is_checkmate())
        board.pop()
    return tuple(mating)


def observe(board: chess.Board, remaining_plies: int, max_plies: int) -> torch.Tensor:
    # The board keeps complete history for rules; the network sees summary features.
    ep = board.ep_square
    extras = (
        float(board.turn),
        float(board.has_kingside_castling_rights(chess.WHITE)),
        float(board.has_queenside_castling_rights(chess.WHITE)),
        float(board.has_kingside_castling_rights(chess.BLACK)),
        float(board.has_queenside_castling_rights(chess.BLACK)),
        (chess.square_file(ep) + 1) / 8 if ep is not None else 0,
        (chess.square_rank(ep) + 1) / 8 if ep is not None else 0,
        min(board.halfmove_clock, 150) / 150,
        float(board.is_repetition(2)),
        remaining_plies / max_plies,
    )
    return torch.cat((encode_board(board).flatten(), torch.tensor(extras, dtype=torch.float32)))


def start_pools() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Fixed disjoint start pools, with separate roots for probe and policy evaluation."""
    rng = random.Random(92704)
    roots: dict[str, str] = {}
    # Use mating nets for a supply of decisive games without changing the reward.
    # Every root is nonterminal and has at least one (but not only) mating move.
    while len(roots) < 144:
        wk, bk, piece = rng.sample(range(64), 3)
        board = chess.Board.empty()
        board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        board.set_piece_at(piece, chess.Piece(rng.choice((chess.QUEEN, chess.ROOK)), chess.WHITE))
        if not board.is_valid() or board.fen() in roots:
            continue
        mates = 0
        moves = list(board.legal_moves)
        for move in moves:
            board.push(move)
            mates += board.is_checkmate()
            board.pop()
        if 0 < mates < len(moves):
            roots[board.fen()] = board.mirror().fen()
    pairs = tuple(roots.items())
    return tuple(fen for pair in pairs[:96] for fen in pair), tuple(
        fen for pair in pairs[96:120] for fen in pair
    ), tuple(fen for pair in pairs[120:] for fen in pair)
