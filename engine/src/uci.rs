use crate::board::{Board, START_FEN};
use crate::movegen;
use crate::perft;
use crate::search::{Limits, Searcher};
use std::io::{self, BufRead};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

const NAME: &str = "ChessEngine";
const AUTHOR: &str = "Christopher";

struct Engine {
    board: Board,
    history: Vec<u64>,
    searcher: Option<Searcher>,
    stop: Arc<AtomicBool>,
    hash_mb: usize,
    worker: Option<JoinHandle<Searcher>>,
}

impl Engine {
    fn new() -> Engine {
        let board = Board::startpos();
        let stop = Arc::new(AtomicBool::new(false));
        Engine {
            history: vec![board.hash()],
            board,
            searcher: Some(Searcher::new(16, Arc::clone(&stop))),
            stop,
            hash_mb: 16,
            worker: None,
        }
    }

    fn wait(&mut self) {
        if let Some(handle) = self.worker.take() {
            if let Ok(searcher) = handle.join() {
                self.searcher = Some(searcher);
            }
        }
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.wait();
    }
}

pub fn run() {
    let mut engine = Engine::new();
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if !handle(&mut engine, line) {
            break;
        }
    }
    engine.stop();
}

fn handle(engine: &mut Engine, line: &str) -> bool {
    let mut parts = line.split_whitespace();
    let Some(cmd) = parts.next() else { return true };
    match cmd {
        "uci" => {
            println!("id name {NAME}");
            println!("id author {AUTHOR}");
            println!("option name Hash type spin default 16 min 1 max 4096");
            println!("uciok");
        }
        "isready" => {
            println!("readyok");
        }
        "ucinewgame" => {
            engine.stop();
            if let Some(s) = &mut engine.searcher {
                s.clear();
            }
            set_position(engine, START_FEN, &[]);
        }
        "setoption" => {
            engine.stop();
            set_option(engine, line);
        }
        "position" => {
            engine.stop();
            position(engine, line);
        }
        "go" => go(engine, line),
        "stop" => engine.stop(),
        "ponderhit" => {}
        "quit" => return false,
        "d" => println!("{}", engine.board),
        "perft" => {
            let depth = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
            let nodes = perft::perft(&engine.board, depth);
            println!("nodes {nodes}");
        }
        "eval" => println!("eval {}", crate::eval::evaluate(&engine.board)),
        _ => {}
    }
    true
}

fn set_option(engine: &mut Engine, line: &str) {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() >= 5 && tokens[1] == "name" && tokens[2].eq_ignore_ascii_case("Hash") && tokens[3] == "value" {
        if let Ok(mb) = tokens[4].parse::<usize>() {
            engine.hash_mb = mb.clamp(1, 4096);
            if let Some(s) = &mut engine.searcher {
                s.set_hash(engine.hash_mb);
            }
        }
    }
}

fn set_position(engine: &mut Engine, fen: &str, moves: &[&str]) {
    let Ok(mut board) = Board::from_fen(fen) else {
        eprintln!("info string invalid fen");
        return;
    };
    let mut history = vec![board.hash()];
    for text in moves {
        let Some(m) = movegen::parse_uci_move(&board, text) else {
            eprintln!("info string illegal move {text}");
            return;
        };
        board = board.try_make(m).unwrap();
        history.push(board.hash());
    }
    engine.board = board;
    engine.history = history;
}

fn position(engine: &mut Engine, line: &str) {
    let rest = line.strip_prefix("position").unwrap().trim();
    let (setup, moves) = match rest.split_once(" moves ") {
        Some((setup, moves)) => (setup.trim(), moves.split_whitespace().collect::<Vec<_>>()),
        None => (rest, Vec::new()),
    };
    if setup == "startpos" {
        set_position(engine, START_FEN, &moves);
    } else if let Some(fen) = setup.strip_prefix("fen ") {
        set_position(engine, fen.trim(), &moves);
    }
}

fn go(engine: &mut Engine, line: &str) {
    engine.stop();
    engine.stop.store(false, Ordering::Relaxed);
    let limits = parse_go(line);
    let board = engine.board;
    let history = engine.history.clone();
    let mut searcher = engine.searcher.take().expect("searcher available");
    engine.worker = Some(thread::spawn(move || {
        let info = searcher.go(&board, &history, &limits, false);
        println!("bestmove {}", info.best.to_uci());
        searcher
    }));
}

fn parse_go(line: &str) -> Limits {
    let mut limits = Limits::default();
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut i = 1;
    while i < tokens.len() {
        match tokens[i] {
            "depth" => {
                limits.depth = tokens.get(i + 1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "movetime" => {
                limits.movetime = tokens.get(i + 1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "wtime" => {
                limits.wtime = tokens.get(i + 1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "btime" => {
                limits.btime = tokens.get(i + 1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "winc" => {
                limits.winc = tokens.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0);
                i += 2;
            }
            "binc" => {
                limits.binc = tokens.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0);
                i += 2;
            }
            "movestogo" => {
                limits.movestogo = tokens.get(i + 1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "nodes" => {
                limits.nodes = tokens.get(i + 1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "infinite" => {
                limits.infinite = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    if limits.depth.is_none()
        && limits.movetime.is_none()
        && limits.wtime.is_none()
        && limits.btime.is_none()
        && limits.nodes.is_none()
        && !limits.infinite
    {
        limits.depth = Some(6);
    }
    limits
}
