use crate::attacks;
use crate::board::{Board, BK, BQ, WK, WQ};
use crate::types::*;

/// Pseudo-legal moves; callers filter with `Board::try_make`.
/// `captures_only` yields captures and queen promotions (for quiescence search).
pub fn generate(b: &Board, list: &mut MoveList, captures_only: bool) {
    let us = b.side();
    let them = us.flip();
    let own = b.colors(us);
    let enemy = b.colors(them);
    let occ = own | enemy;

    let (up, start_rank, promo_rank): (i8, u8, u8) = match us {
        Color::White => (8, 1, 7),
        Color::Black => (-8, 6, 0),
    };
    for from in Bits(b.pieces_of(us, PieceType::Pawn)) {
        let to = (from as i8 + up) as Square;
        let promo = rank_of(to) == promo_rank;
        if occ & bit(to) == 0 {
            if promo {
                push_promotions(list, from, to, false, captures_only);
            } else if !captures_only {
                list.push(Move::new(from, to, Move::QUIET));
                if rank_of(from) == start_rank {
                    let to2 = (to as i8 + up) as Square;
                    if occ & bit(to2) == 0 {
                        list.push(Move::new(from, to2, Move::DOUBLE_PUSH));
                    }
                }
            }
        }
        for to in Bits(attacks::pawn(us, from) & enemy) {
            if promo {
                push_promotions(list, from, to, true, captures_only);
            } else {
                list.push(Move::new(from, to, Move::CAPTURE));
            }
        }
        if let Some(ep) = b.ep() {
            if attacks::pawn(us, from) & bit(ep) != 0 {
                list.push(Move::new(from, ep, Move::EP_CAPTURE));
            }
        }
    }

    let targets = if captures_only { enemy } else { !own };
    for kind in [PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen, PieceType::King] {
        for from in Bits(b.pieces_of(us, kind)) {
            let att = match kind {
                PieceType::Knight => attacks::knight(from),
                PieceType::Bishop => attacks::bishop(from, occ),
                PieceType::Rook => attacks::rook(from, occ),
                PieceType::Queen => attacks::queen(from, occ),
                _ => attacks::king(from),
            };
            for to in Bits(att & targets) {
                let flag = if enemy & bit(to) != 0 { Move::CAPTURE } else { Move::QUIET };
                list.push(Move::new(from, to, flag));
            }
        }
    }

    if !captures_only {
        let (ks, qs, k) = match us {
            Color::White => (WK, WQ, 4),
            Color::Black => (BK, BQ, 60),
        };
        let rights = b.castling();
        if rights & (ks | qs) != 0 && !b.is_attacked(k, them) {
            if rights & ks != 0
                && occ & (bit(k + 1) | bit(k + 2)) == 0
                && !b.is_attacked(k + 1, them)
                && !b.is_attacked(k + 2, them)
            {
                list.push(Move::new(k, k + 2, Move::KING_CASTLE));
            }
            if rights & qs != 0
                && occ & (bit(k - 1) | bit(k - 2) | bit(k - 3)) == 0
                && !b.is_attacked(k - 1, them)
                && !b.is_attacked(k - 2, them)
            {
                list.push(Move::new(k, k - 2, Move::QUEEN_CASTLE));
            }
        }
    }
}

fn push_promotions(list: &mut MoveList, from: Square, to: Square, capture: bool, queen_only: bool) {
    let base = if capture { Move::PROMO_CAPTURE } else { Move::PROMO };
    if queen_only {
        list.push(Move::new(from, to, base | 3));
        return;
    }
    for piece in [3, 0, 1, 2] {
        list.push(Move::new(from, to, base | piece));
    }
}

pub fn legal_moves(b: &Board) -> MoveList {
    let mut pseudo = MoveList::new();
    generate(b, &mut pseudo, false);
    let mut legal = MoveList::new();
    for &m in pseudo.as_slice() {
        if b.try_make(m).is_some() {
            legal.push(m);
        }
    }
    legal
}

/// Finds the legal move matching a UCI string such as `e2e4` or `e7e8q`.
pub fn parse_uci_move(b: &Board, s: &str) -> Option<Move> {
    legal_moves(b).as_slice().iter().copied().find(|m| m.to_uci() == s)
}
