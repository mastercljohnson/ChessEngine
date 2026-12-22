use crate::board::Board;
use crate::movegen;
use crate::types::*;
use std::time::Instant;

pub fn perft(b: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    movegen::generate(b, &mut list, false);
    let mut nodes = 0;
    for &m in list.as_slice() {
        if let Some(child) = b.try_make(m) {
            nodes += if depth == 1 { 1 } else { perft(&child, depth - 1) };
        }
    }
    nodes
}

/// Node count per root move, sorted by UCI string (same layout as Stockfish's `go perft`).
pub fn divide(b: &Board, depth: u32) -> Vec<(Move, u64)> {
    let mut out: Vec<(Move, u64)> = movegen::legal_moves(b)
        .as_slice()
        .iter()
        .map(|&m| (m, perft(&b.try_make(m).unwrap(), depth.saturating_sub(1))))
        .collect();
    out.sort_by_key(|(m, _)| m.to_uci());
    out
}

pub struct PerftCase {
    pub name: &'static str,
    pub fen: &'static str,
    /// `counts[d - 1]` is the node count at depth `d`.
    pub counts: &'static [u64],
}

/// Reference positions from https://www.chessprogramming.org/Perft_Results
pub const SUITE: &[PerftCase] = &[
    PerftCase {
        name: "startpos",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        counts: &[20, 400, 8_902, 197_281, 4_865_609, 119_060_324],
    },
    PerftCase {
        name: "kiwipete",
        fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        counts: &[48, 2_039, 97_862, 4_085_603, 193_690_690],
    },
    PerftCase {
        name: "position3",
        fen: "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        counts: &[14, 191, 2_812, 43_238, 674_624, 11_030_083, 178_633_661],
    },
    PerftCase {
        name: "position4",
        fen: "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        counts: &[6, 264, 9_467, 422_333, 15_833_292],
    },
    PerftCase {
        name: "position4-mirrored",
        fen: "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        counts: &[6, 264, 9_467, 422_333, 15_833_292],
    },
    PerftCase {
        name: "position5",
        fen: "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        counts: &[44, 1_486, 62_379, 2_103_487, 89_941_194],
    },
    PerftCase {
        name: "position6",
        fen: "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        counts: &[46, 2_079, 89_890, 3_894_594, 164_075_551],
    },
];

/// Runs every suite depth whose expected count is at most `max_nodes`. Returns true if all pass.
pub fn run_suite(max_nodes: u64, verbose: bool) -> bool {
    let mut all_ok = true;
    let mut total_nodes = 0u64;
    let start = Instant::now();
    for case in SUITE {
        let board = Board::from_fen(case.fen).expect("suite FEN is valid");
        for (i, &expected) in case.counts.iter().enumerate() {
            if expected > max_nodes {
                break;
            }
            let depth = i as u32 + 1;
            let t = Instant::now();
            let got = perft(&board, depth);
            total_nodes += got;
            let ok = got == expected;
            all_ok &= ok;
            if verbose || !ok {
                println!(
                    "{:<20} depth {depth}  {:>12}  expected {:>12}  {:>7.2}s  {}",
                    case.name,
                    got,
                    expected,
                    t.elapsed().as_secs_f64(),
                    if ok { "ok" } else { "FAIL" }
                );
            }
        }
    }
    let secs = start.elapsed().as_secs_f64();
    if verbose {
        println!(
            "\n{} nodes in {secs:.2}s ({:.1} Mnps): {}",
            total_nodes,
            total_nodes as f64 / secs.max(1e-9) / 1e6,
            if all_ok { "ALL PASSED" } else { "FAILURES" }
        );
    }
    all_ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn perft_suite() {
        assert!(run_suite(2_000_000, false));
    }

    #[test]
    fn fen_roundtrip() {
        for case in SUITE {
            let b = Board::from_fen(case.fen).unwrap();
            assert_eq!(b.to_fen(), case.fen);
        }
    }

    #[test]
    fn incremental_hash_matches_full_recompute() {
        let mut rng = Rng::new(42);
        for case in SUITE {
            for _ in 0..50 {
                let mut b = Board::from_fen(case.fen).unwrap();
                for _ in 0..40 {
                    let moves = movegen::legal_moves(&b);
                    if moves.is_empty() {
                        break;
                    }
                    let m = moves.as_slice()[rng.below(moves.len())];
                    b = b.try_make(m).unwrap();
                    assert_eq!(b.hash(), b.compute_hash(), "after {m} in {}", b.to_fen());
                    let reparsed = Board::from_fen(&b.to_fen()).unwrap();
                    assert_eq!(b.hash(), reparsed.hash(), "FEN roundtrip hash for {}", b.to_fen());
                }
            }
        }
    }
}
