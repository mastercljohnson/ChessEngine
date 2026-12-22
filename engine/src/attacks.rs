//! Precomputed attack tables. Sliders use the "classical approach": ray tables plus a
//! bitscan to find the first blocker. Magic bitboards are a drop-in speedup later.

use crate::types::*;

const fn leaper_table(deltas: &[(i32, i32)]) -> [Bitboard; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq % 8) as i32;
        let r = (sq / 8) as i32;
        let mut i = 0;
        while i < deltas.len() {
            let nf = f + deltas[i].0;
            let nr = r + deltas[i].1;
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                table[sq] |= 1u64 << (nr * 8 + nf);
            }
            i += 1;
        }
        sq += 1;
    }
    table
}

pub static KNIGHT: [Bitboard; 64] =
    leaper_table(&[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);

pub static KING: [Bitboard; 64] =
    leaper_table(&[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]);

/// `PAWN[color][sq]`: squares attacked by a pawn of `color` standing on `sq`.
pub static PAWN: [[Bitboard; 64]; 2] =
    [leaper_table(&[(-1, 1), (1, 1)]), leaper_table(&[(-1, -1), (1, -1)])];

/// N, NE, E, SE, S, SW, W, NW. N, NE, E and NW move towards higher square indices.
const DIRS: [(i32, i32); 8] = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)];

const fn gen_rays() -> [[Bitboard; 64]; 8] {
    let mut rays = [[0u64; 64]; 8];
    let mut d = 0;
    while d < 8 {
        let mut sq = 0;
        while sq < 64 {
            let mut f = (sq % 8) as i32 + DIRS[d].0;
            let mut r = (sq / 8) as i32 + DIRS[d].1;
            while f >= 0 && f < 8 && r >= 0 && r < 8 {
                rays[d][sq] |= 1u64 << (r * 8 + f);
                f += DIRS[d].0;
                r += DIRS[d].1;
            }
            sq += 1;
        }
        d += 1;
    }
    rays
}

static RAYS: [[Bitboard; 64]; 8] = gen_rays();

#[inline]
fn ray(dir: usize, sq: Square, occ: Bitboard) -> Bitboard {
    let r = RAYS[dir][sq as usize];
    let blockers = r & occ;
    if blockers == 0 {
        return r;
    }
    let first = if dir <= 2 || dir == 7 {
        blockers.trailing_zeros()
    } else {
        63 - blockers.leading_zeros()
    };
    r ^ RAYS[dir][first as usize]
}

#[inline]
pub fn knight(sq: Square) -> Bitboard {
    KNIGHT[sq as usize]
}

#[inline]
pub fn king(sq: Square) -> Bitboard {
    KING[sq as usize]
}

#[inline]
pub fn pawn(color: Color, sq: Square) -> Bitboard {
    PAWN[color.idx()][sq as usize]
}

#[inline]
pub fn bishop(sq: Square, occ: Bitboard) -> Bitboard {
    ray(1, sq, occ) | ray(3, sq, occ) | ray(5, sq, occ) | ray(7, sq, occ)
}

#[inline]
pub fn rook(sq: Square, occ: Bitboard) -> Bitboard {
    ray(0, sq, occ) | ray(2, sq, occ) | ray(4, sq, occ) | ray(6, sq, occ)
}

#[inline]
pub fn queen(sq: Square, occ: Bitboard) -> Bitboard {
    bishop(sq, occ) | rook(sq, occ)
}
