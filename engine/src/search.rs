use crate::board::Board;
use crate::eval;
use crate::movegen;
use crate::tt::{Bound, TranspositionTable};
use crate::types::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const MAX_PLY: usize = 128;
pub const MATE: i32 = 30_000;
pub const MATE_IN_MAX: i32 = MATE - MAX_PLY as i32;
const INF: i32 = 32_000;

#[derive(Clone, Debug)]
pub struct Limits {
    pub depth: Option<u32>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: u64,
    pub binc: u64,
    pub movestogo: Option<u32>,
    pub nodes: Option<u64>,
    pub infinite: bool,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            depth: None,
            movetime: None,
            wtime: None,
            btime: None,
            winc: 0,
            binc: 0,
            movestogo: None,
            nodes: None,
            infinite: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SearchInfo {
    pub best: Move,
    pub score: i32,
    pub depth: u32,
    pub nodes: u64,
    pub time_ms: u64,
}

pub struct Searcher {
    pub tt: TranspositionTable,
    stop: Arc<AtomicBool>,
    killers: [[Move; 2]; MAX_PLY],
    history: [[i32; 64]; 64],
    nodes: u64,
    start: Instant,
    soft: Option<Duration>,
    hard: Option<Duration>,
    node_limit: Option<u64>,
    aborted: bool,
    silent: bool,
}

impl Searcher {
    pub fn new(hash_mb: usize, stop: Arc<AtomicBool>) -> Searcher {
        Searcher {
            tt: TranspositionTable::new(hash_mb),
            stop,
            killers: [[Move::NULL; 2]; MAX_PLY],
            history: [[0; 64]; 64],
            nodes: 0,
            start: Instant::now(),
            soft: None,
            hard: None,
            node_limit: None,
            aborted: false,
            silent: false,
        }
    }

    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    pub fn set_hash(&mut self, mb: usize) {
        self.tt.resize(mb.clamp(1, 4096));
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.history = [[0; 64]; 64];
    }

    /// Iterative deepening. `history` is every position hash of the game, including the current one.
    pub fn go(&mut self, board: &Board, history: &[u64], limits: &Limits, silent: bool) -> SearchInfo {
        self.stop.store(false, Ordering::Relaxed);
        self.nodes = 0;
        self.aborted = false;
        self.silent = silent;
        self.start = Instant::now();
        self.node_limit = limits.nodes;
        let (soft, hard) = time_budget(board.side(), limits);
        self.soft = soft;
        self.hard = hard;

        let legal = movegen::legal_moves(board);
        let mut best = SearchInfo {
            best: legal.as_slice().first().copied().unwrap_or(Move::NULL),
            score: 0,
            depth: 0,
            nodes: 0,
            time_ms: 0,
        };
        if legal.is_empty() {
            return best;
        }

        let max_depth = limits.depth.unwrap_or(MAX_PLY as u32 - 1).min(MAX_PLY as u32 - 1);
        let mut path = history.to_vec();
        for depth in 1..=max_depth {
            let score = self.negamax(board, &mut path, depth as i32, 0, -INF, INF, false);
            if self.aborted && depth > 1 {
                break;
            }
            let tt_move = self.tt.probe(board.hash()).map(|e| e.mv).unwrap_or(Move::NULL);
            if !tt_move.is_null() {
                best.best = tt_move;
            }
            best.score = score;
            best.depth = depth;
            best.nodes = self.nodes;
            best.time_ms = self.start.elapsed().as_millis() as u64;
            if !silent {
                print_info(&best, &self.pv(board, depth));
            }
            if score.abs() >= MATE_IN_MAX {
                break;
            }
            if let Some(soft) = self.soft {
                if self.start.elapsed() >= soft {
                    break;
                }
            }
        }
        best.nodes = self.nodes;
        best.time_ms = self.start.elapsed().as_millis() as u64;
        best
    }

    fn negamax(
        &mut self,
        board: &Board,
        path: &mut Vec<u64>,
        depth: i32,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        null_ok: bool,
    ) -> i32 {
        if self.should_stop() {
            self.aborted = true;
            return 0;
        }
        self.nodes += 1;

        let in_check = board.in_check();
        if ply > 0 && (is_draw(board, path) || ply >= MAX_PLY - 1) {
            return 0;
        }
        if depth <= 0 {
            return self.quiesce(board, ply, alpha, beta);
        }

        let pv_node = beta - alpha > 1;
        let key = board.hash();
        let mut tt_move = Move::NULL;
        if let Some(entry) = self.tt.probe(key) {
            tt_move = entry.mv;
            if !pv_node && entry.depth as i32 >= depth {
                let score = score_from_tt(entry.score as i32, ply);
                match entry.bound {
                    Bound::Exact => return score,
                    Bound::Lower if score >= beta => return score,
                    Bound::Upper if score <= alpha => return score,
                    _ => {}
                }
            }
        }

        let static_eval = eval::evaluate(board);

        if !pv_node && !in_check && depth <= 6 && static_eval - 80 * depth >= beta && static_eval.abs() < MATE_IN_MAX {
            return static_eval;
        }

        if null_ok
            && !pv_node
            && !in_check
            && depth >= 3
            && static_eval >= beta
            && board.has_non_pawn_material(board.side())
        {
            let next = board.null_move();
            path.push(next.hash());
            let r = 2 + depth / 4;
            let score = -self.negamax(&next, path, depth - 1 - r, ply + 1, -beta, -beta + 1, false);
            path.pop();
            if self.aborted {
                return 0;
            }
            if score >= beta {
                return score;
            }
        }

        let mut moves = MoveList::new();
        movegen::generate(board, &mut moves, false);
        self.order(board, &mut moves, tt_move, ply);

        let alpha_orig = alpha;
        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut legal = 0;

        for &m in moves.as_slice() {
            let Some(next) = board.try_make(m) else { continue };
            legal += 1;
            path.push(next.hash());

            let gives_check = next.in_check();
            let mut new_depth = depth - 1;
            if gives_check {
                new_depth += 1;
            }

            let mut score;
            if legal == 1 {
                score = -self.negamax(&next, path, new_depth, ply + 1, -beta, -alpha, true);
            } else {
                let reduce = !in_check && !m.is_capture() && !m.is_promotion() && depth >= 3 && legal > 3 && !gives_check;
                let search_depth = if reduce { new_depth - 1 } else { new_depth };
                score = -self.negamax(&next, path, search_depth, ply + 1, -alpha - 1, -alpha, true);
                if reduce && score > alpha {
                    score = -self.negamax(&next, path, new_depth, ply + 1, -alpha - 1, -alpha, true);
                }
                if score > alpha && score < beta {
                    score = -self.negamax(&next, path, new_depth, ply + 1, -beta, -alpha, true);
                }
            }
            path.pop();

            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = m;
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                if !m.is_capture() {
                    self.store_killer(ply, m);
                    let h = &mut self.history[m.from() as usize][m.to() as usize];
                    *h += depth * depth;
                }
                break;
            }
        }

        if legal == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }

        let bound = if best_score >= beta {
            Bound::Lower
        } else if best_score > alpha_orig {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt.store(key, best_move, score_to_tt(best_score, ply), depth, bound);
        best_score
    }

    fn quiesce(&mut self, board: &Board, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        if self.should_stop() {
            self.aborted = true;
            return 0;
        }
        self.nodes += 1;
        if ply >= MAX_PLY - 1 {
            return eval::evaluate(board);
        }

        let in_check = board.in_check();
        let mut best = if in_check { -INF } else { eval::evaluate(board) };
        if !in_check {
            if best >= beta {
                return best;
            }
            if best > alpha {
                alpha = best;
            }
        }

        let mut moves = MoveList::new();
        movegen::generate(board, &mut moves, !in_check);
        self.order(board, &mut moves, Move::NULL, ply);

        let mut legal = 0;
        for &m in moves.as_slice() {
            let Some(next) = board.try_make(m) else { continue };
            legal += 1;
            let score = -self.quiesce(&next, ply + 1, -beta, -alpha);
            if self.aborted {
                return 0;
            }
            if score > best {
                best = score;
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                break;
            }
        }
        if in_check && legal == 0 {
            return -MATE + ply as i32;
        }
        best
    }

    fn order(&self, board: &Board, moves: &mut MoveList, tt_move: Move, ply: usize) {
        let mut scored: Vec<(i32, Move)> = moves
            .as_slice()
            .iter()
            .map(|&m| (self.move_score(board, m, tt_move, ply), m))
            .collect();
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (i, (_, m)) in scored.into_iter().enumerate() {
            moves.as_mut_slice()[i] = m;
        }
    }

    fn move_score(&self, board: &Board, m: Move, tt_move: Move, ply: usize) -> i32 {
        if m == tt_move {
            return 1_000_000;
        }
        if m.is_capture() {
            let victim = if m.is_ep() {
                PieceType::Pawn
            } else {
                board.piece_at(m.to()).map(|p| p.kind).unwrap_or(PieceType::Pawn)
            };
            let attacker = board.piece_at(m.from()).map(|p| p.kind).unwrap_or(PieceType::Pawn);
            let promo = m.promotion().map(|p| eval::PIECE_VALUES[p.idx()]).unwrap_or(0);
            return 100_000 + eval::PIECE_VALUES[victim.idx()] * 16 - eval::PIECE_VALUES[attacker.idx()] + promo;
        }
        if m.is_promotion() {
            return 90_000 + m.promotion().map(|p| eval::PIECE_VALUES[p.idx()]).unwrap_or(0);
        }
        if ply < MAX_PLY {
            if m == self.killers[ply][0] {
                return 80_000;
            }
            if m == self.killers[ply][1] {
                return 70_000;
            }
        }
        self.history[m.from() as usize][m.to() as usize]
    }

    fn store_killer(&mut self, ply: usize, m: Move) {
        if ply >= MAX_PLY || self.killers[ply][0] == m {
            return;
        }
        self.killers[ply][1] = self.killers[ply][0];
        self.killers[ply][0] = m;
    }

    fn pv(&self, board: &Board, depth: u32) -> Vec<Move> {
        let mut pv = Vec::new();
        let mut b = *board;
        let mut seen = Vec::new();
        for _ in 0..depth {
            let Some(entry) = self.tt.probe(b.hash()) else { break };
            if entry.mv.is_null() || seen.contains(&b.hash()) {
                break;
            }
            let Some(next) = b.try_make(entry.mv) else { break };
            seen.push(b.hash());
            pv.push(entry.mv);
            b = next;
        }
        pv
    }

    fn should_stop(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.nodes & 2047 == 0 {
            if self.stop.load(Ordering::Relaxed) {
                return true;
            }
            if let Some(limit) = self.node_limit {
                if self.nodes >= limit {
                    return true;
                }
            }
            if let Some(hard) = self.hard {
                if self.start.elapsed() >= hard {
                    return true;
                }
            }
        }
        false
    }
}

fn is_draw(board: &Board, path: &[u64]) -> bool {
    if board.halfmove() >= 100 || board.is_insufficient_material() {
        return true;
    }
    let key = board.hash();
    let window = board.halfmove() as usize;
    let start = path.len().saturating_sub(window + 1);
    path[start..path.len().saturating_sub(1)].iter().filter(|&&k| k == key).count() >= 1
}

fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_IN_MAX {
        score + ply as i32
    } else if score <= -MATE_IN_MAX {
        score - ply as i32
    } else {
        score
    }
}

fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_IN_MAX {
        score - ply as i32
    } else if score <= -MATE_IN_MAX {
        score + ply as i32
    } else {
        score
    }
}

fn time_budget(side: Color, limits: &Limits) -> (Option<Duration>, Option<Duration>) {
    if limits.infinite || limits.depth.is_some() && limits.wtime.is_none() && limits.movetime.is_none() {
        if limits.movetime.is_none() && limits.wtime.is_none() && limits.btime.is_none() {
            return (None, None);
        }
    }
    if let Some(ms) = limits.movetime {
        let t = Duration::from_millis(ms.max(1));
        return (Some(t), Some(t));
    }
    let (time, inc) = match side {
        Color::White => (limits.wtime, limits.winc),
        Color::Black => (limits.btime, limits.binc),
    };
    let Some(time) = time else {
        return (None, None);
    };
    let moves = limits.movestogo.unwrap_or(30).max(1) as u64;
    let soft = (time / moves + inc * 3 / 4).max(1).min(time.saturating_sub(20).max(1));
    let hard = (soft * 3).min(time.saturating_sub(20).max(1)).max(soft);
    (Some(Duration::from_millis(soft)), Some(Duration::from_millis(hard)))
}

fn print_info(info: &SearchInfo, pv: &[Move]) {
    let score = if info.score.abs() >= MATE_IN_MAX {
        let plies = MATE - info.score.abs();
        let moves = (plies + 1) / 2;
        if info.score > 0 {
            format!("mate {moves}")
        } else {
            format!("mate -{moves}")
        }
    } else {
        format!("cp {}", info.score)
    };
    let nps = if info.time_ms == 0 { 0 } else { info.nodes * 1000 / info.time_ms };
    let pv_str: Vec<String> = pv.iter().map(|m| m.to_uci()).collect();
    println!(
        "info depth {} score {score} nodes {} nps {nps} time {} pv {}",
        info.depth,
        info.nodes,
        info.time_ms,
        pv_str.join(" ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_mate_in_one() {
        let board = Board::from_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
        let mut searcher = Searcher::new(1, Arc::new(AtomicBool::new(false)));
        let info = searcher.go(&board, &[board.hash()], &Limits { depth: Some(3), ..Limits::default() }, true);
        assert_eq!(info.best.to_uci(), "e1e8");
        assert!(info.score >= MATE_IN_MAX);
    }
}
