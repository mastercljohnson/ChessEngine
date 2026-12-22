use crate::attacks;
use crate::types::*;
use crate::zobrist::KEYS;
use std::fmt;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

pub const WK: u8 = 1;
pub const WQ: u8 = 2;
pub const BK: u8 = 4;
pub const BQ: u8 = 8;

const fn castle_keep() -> [u8; 64] {
    let mut t = [15u8; 64];
    t[0] = 15 & !WQ;
    t[7] = 15 & !WK;
    t[4] = 15 & !(WK | WQ);
    t[56] = 15 & !BQ;
    t[63] = 15 & !BK;
    t[60] = 15 & !(BK | BQ);
    t
}

/// Castling rights that survive a move touching this square.
static CASTLE_KEEP: [u8; 64] = castle_keep();

/// Copy-make board: moves are applied to a copy, so there is no unmake.
#[derive(Clone, Copy)]
pub struct Board {
    pieces: [Bitboard; 6],
    colors: [Bitboard; 2],
    mailbox: [Option<Piece>; 64],
    side: Color,
    castling: u8,
    ep: Option<Square>,
    halfmove: u16,
    fullmove: u16,
    hash: u64,
}

impl Board {
    fn empty() -> Board {
        Board {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [None; 64],
            side: Color::White,
            castling: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
        }
    }

    pub fn startpos() -> Board {
        Board::from_fen(START_FEN).expect("start FEN is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("FEN needs at least 4 fields: '{fen}'"));
        }
        let mut b = Board::empty();

        let (mut rank, mut file) = (7i32, 0i32);
        for c in parts[0].chars() {
            match c {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => file += c as i32 - '0' as i32,
                _ => {
                    let p = Piece::from_char(c).ok_or_else(|| format!("bad piece '{c}' in FEN"))?;
                    if !(0..8).contains(&file) || !(0..8).contains(&rank) {
                        return Err(format!("FEN board overflows: '{}'", parts[0]));
                    }
                    b.put((rank * 8 + file) as Square, p);
                    file += 1;
                }
            }
        }
        for color in [Color::White, Color::Black] {
            if b.pieces_of(color, PieceType::King).count_ones() != 1 {
                return Err(format!("FEN must have exactly one {color:?} king"));
            }
        }

        b.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            s => return Err(format!("bad side to move '{s}'")),
        };

        for c in parts[2].chars() {
            b.castling |= match c {
                'K' => WK,
                'Q' => WQ,
                'k' => BK,
                'q' => BQ,
                '-' => 0,
                _ => return Err(format!("bad castling field '{}'", parts[2])),
            };
        }
        let has = |b: &Board, sq: usize, c: Color, k: PieceType| b.mailbox[sq] == Some(Piece::new(c, k));
        if !has(&b, 4, Color::White, PieceType::King) {
            b.castling &= !(WK | WQ);
        }
        if !has(&b, 7, Color::White, PieceType::Rook) {
            b.castling &= !WK;
        }
        if !has(&b, 0, Color::White, PieceType::Rook) {
            b.castling &= !WQ;
        }
        if !has(&b, 60, Color::Black, PieceType::King) {
            b.castling &= !(BK | BQ);
        }
        if !has(&b, 63, Color::Black, PieceType::Rook) {
            b.castling &= !BK;
        }
        if !has(&b, 56, Color::Black, PieceType::Rook) {
            b.castling &= !BQ;
        }

        if parts[3] != "-" {
            let ep = parse_square(parts[3]).ok_or_else(|| format!("bad en passant square '{}'", parts[3]))?;
            if b.ep_capturable(ep, b.side) {
                b.ep = Some(ep);
            }
        }

        b.halfmove = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        b.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);

        b.hash ^= KEYS.castling[b.castling as usize];
        if let Some(ep) = b.ep {
            b.hash ^= KEYS.ep_file[file_of(ep) as usize];
        }
        if b.side == Color::Black {
            b.hash ^= KEYS.side;
        }
        Ok(b)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(90);
        for rank in (0..8).rev() {
            let mut empty = 0u8;
            for file in 0..8 {
                match self.mailbox[rank * 8 + file] {
                    Some(p) => {
                        if empty > 0 {
                            s.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        s.push(p.to_char());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.side == Color::White { " w " } else { " b " });
        if self.castling == 0 {
            s.push('-');
        }
        for (flag, c) in [(WK, 'K'), (WQ, 'Q'), (BK, 'k'), (BQ, 'q')] {
            if self.castling & flag != 0 {
                s.push(c);
            }
        }
        match self.ep {
            Some(ep) => s.push_str(&format!(" {}", square_name(ep))),
            None => s.push_str(" -"),
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    #[inline]
    pub fn side(&self) -> Color {
        self.side
    }

    #[inline]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    pub fn halfmove(&self) -> u16 {
        self.halfmove
    }

    #[inline]
    pub fn castling(&self) -> u8 {
        self.castling
    }

    #[inline]
    pub fn ep(&self) -> Option<Square> {
        self.ep
    }

    #[inline]
    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq as usize]
    }

    #[inline]
    pub fn pieces(&self, kind: PieceType) -> Bitboard {
        self.pieces[kind.idx()]
    }

    #[inline]
    pub fn colors(&self, color: Color) -> Bitboard {
        self.colors[color.idx()]
    }

    #[inline]
    pub fn pieces_of(&self, color: Color, kind: PieceType) -> Bitboard {
        self.pieces[kind.idx()] & self.colors[color.idx()]
    }

    #[inline]
    pub fn occupied(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    #[inline]
    pub fn king_sq(&self, color: Color) -> Square {
        self.pieces_of(color, PieceType::King).trailing_zeros() as Square
    }

    #[inline]
    fn put(&mut self, sq: Square, p: Piece) {
        let b = bit(sq);
        self.pieces[p.kind.idx()] |= b;
        self.colors[p.color.idx()] |= b;
        self.mailbox[sq as usize] = Some(p);
        self.hash ^= KEYS.pieces[p.idx()][sq as usize];
    }

    #[inline]
    fn remove(&mut self, sq: Square) -> Piece {
        let p = self.mailbox[sq as usize].expect("remove from empty square");
        let b = bit(sq);
        self.pieces[p.kind.idx()] ^= b;
        self.colors[p.color.idx()] ^= b;
        self.mailbox[sq as usize] = None;
        self.hash ^= KEYS.pieces[p.idx()][sq as usize];
        p
    }

    /// True if a pawn of `by` could capture en passant onto `ep`.
    #[inline]
    fn ep_capturable(&self, ep: Square, by: Color) -> bool {
        attacks::pawn(by.flip(), ep) & self.pieces_of(by, PieceType::Pawn) != 0
    }

    pub fn is_attacked(&self, sq: Square, by: Color) -> bool {
        let occ = self.occupied();
        let them = self.colors[by.idx()];
        let diag = (self.pieces(PieceType::Bishop) | self.pieces(PieceType::Queen)) & them;
        let ortho = (self.pieces(PieceType::Rook) | self.pieces(PieceType::Queen)) & them;
        attacks::knight(sq) & self.pieces(PieceType::Knight) & them != 0
            || attacks::pawn(by.flip(), sq) & self.pieces(PieceType::Pawn) & them != 0
            || attacks::king(sq) & self.pieces(PieceType::King) & them != 0
            || attacks::bishop(sq, occ) & diag != 0
            || attacks::rook(sq, occ) & ortho != 0
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.is_attacked(self.king_sq(self.side), self.side.flip())
    }

    /// Applies a pseudo-legal move in place. Does not check legality.
    pub fn make_move(&mut self, m: Move) {
        let us = self.side;
        let them = us.flip();
        let (from, to) = (m.from(), m.to());
        let piece = self.mailbox[from as usize].expect("make_move: no piece on from-square");

        if let Some(ep) = self.ep.take() {
            self.hash ^= KEYS.ep_file[file_of(ep) as usize];
        }
        self.halfmove += 1;

        if m.is_ep() {
            let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
            self.remove(cap_sq);
        } else if m.is_capture() {
            self.remove(to);
        }
        if piece.kind == PieceType::Pawn || m.is_capture() {
            self.halfmove = 0;
        }

        self.remove(from);
        let placed = match m.promotion() {
            Some(kind) => Piece::new(us, kind),
            None => piece,
        };
        self.put(to, placed);

        if m.is_castle() {
            let (rook_from, rook_to) = match to {
                6 => (7, 5),
                2 => (0, 3),
                62 => (63, 61),
                58 => (56, 59),
                _ => unreachable!("bad castle target"),
            };
            let rook = self.remove(rook_from);
            self.put(rook_to, rook);
        }

        if m.is_double_push() {
            let ep = (from + to) / 2;
            if self.ep_capturable(ep, them) {
                self.ep = Some(ep);
                self.hash ^= KEYS.ep_file[file_of(ep) as usize];
            }
        }

        let new_rights = self.castling & CASTLE_KEEP[from as usize] & CASTLE_KEEP[to as usize];
        if new_rights != self.castling {
            self.hash ^= KEYS.castling[self.castling as usize] ^ KEYS.castling[new_rights as usize];
            self.castling = new_rights;
        }

        self.side = them;
        self.hash ^= KEYS.side;
        if us == Color::Black {
            self.fullmove += 1;
        }
    }

    /// Returns the position after `m` if it does not leave our king in check.
    #[inline]
    pub fn try_make(&self, m: Move) -> Option<Board> {
        let mut next = *self;
        next.make_move(m);
        (!next.is_attacked(next.king_sq(self.side), next.side)).then_some(next)
    }

    /// Passes the turn. The halfmove reset stops repetition checks looking across it.
    pub fn null_move(&self) -> Board {
        let mut next = *self;
        if let Some(ep) = next.ep.take() {
            next.hash ^= KEYS.ep_file[file_of(ep) as usize];
        }
        next.side = self.side.flip();
        next.hash ^= KEYS.side;
        next.halfmove = 0;
        next
    }

    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let pawns_and_king = self.pieces(PieceType::Pawn) | self.pieces(PieceType::King);
        self.colors[color.idx()] & !pawns_and_king != 0
    }

    /// K vs K, K+minor vs K.
    pub fn is_insufficient_material(&self) -> bool {
        let heavy = self.pieces(PieceType::Pawn) | self.pieces(PieceType::Rook) | self.pieces(PieceType::Queen);
        let minors = self.pieces(PieceType::Knight) | self.pieces(PieceType::Bishop);
        heavy == 0 && minors.count_ones() <= 1
    }

    /// Full recomputation of the Zobrist key, used to test incremental updates.
    pub fn compute_hash(&self) -> u64 {
        let mut h = 0;
        for sq in Bits(self.occupied()) {
            let p = self.mailbox[sq as usize].unwrap();
            h ^= KEYS.pieces[p.idx()][sq as usize];
        }
        h ^= KEYS.castling[self.castling as usize];
        if let Some(ep) = self.ep {
            h ^= KEYS.ep_file[file_of(ep) as usize];
        }
        if self.side == Color::Black {
            h ^= KEYS.side;
        }
        h
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "  +---+---+---+---+---+---+---+---+")?;
        for rank in (0..8).rev() {
            write!(f, "{} |", rank + 1)?;
            for file in 0..8 {
                let c = self.mailbox[rank * 8 + file].map_or(' ', Piece::to_char);
                write!(f, " {c} |")?;
            }
            writeln!(f)?;
            writeln!(f, "  +---+---+---+---+---+---+---+---+")?;
        }
        writeln!(f, "    a   b   c   d   e   f   g   h")?;
        writeln!(f)?;
        writeln!(f, "FEN: {}", self.to_fen())?;
        write!(f, "Key: {:016X}", self.hash)
    }
}
