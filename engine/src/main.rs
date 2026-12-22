use engine::board::Board;
use engine::gui::{self, GuiOptions};
use engine::perft;
use engine::uci;
use std::env;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("uci") => uci::run(),
        Some("gui") | Some("--gui") => gui::run(parse_gui_options(&args[1..])),
        Some("perft") => {
            let depth = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(5);
            let board = match args.get(2) {
                Some(fen) => Board::from_fen(fen).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(1);
                }),
                None => Board::startpos(),
            };
            for (m, n) in perft::divide(&board, depth) {
                println!("{m}: {n}");
            }
            println!("\nnodes {}", perft::perft(&board, depth));
        }
        Some("perftsuite") => {
            let max_nodes = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2_000_000);
            if !perft::run_suite(max_nodes, true) {
                std::process::exit(1);
            }
        }
        Some(other) => {
            eprintln!("unknown command '{other}'");
            print_usage();
            std::process::exit(1);
        }
    }
}

fn parse_gui_options(args: &[String]) -> GuiOptions {
    let mut options = GuiOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--black" => options.human_white = false,
            "--white" => options.human_white = true,
            "--fen" => {
                i += 1;
                let Some(fen) = args.get(i) else {
                    eprintln!("--fen needs a FEN string");
                    std::process::exit(1);
                };
                if Board::from_fen(fen).is_err() {
                    eprintln!("invalid FEN '{fen}'");
                    std::process::exit(1);
                }
                options.fen = fen.clone();
            }
            other => {
                eprintln!("unknown gui option '{other}'");
                print_usage();
                std::process::exit(1);
            }
        }
        i += 1;
    }
    options
}

fn print_usage() {
    eprintln!("usage: engine            start UCI");
    eprintln!("       engine gui [--black] [--fen FEN]");
    eprintln!("       engine --gui [--black] [--fen FEN]");
    eprintln!("       engine perft [depth] [fen]");
    eprintln!("       engine perftsuite [max_nodes]");
}
