//! Optional desktop GUI: play a game as a human and inspect generated moves.

use crate::board::{Board, START_FEN};
use crate::eval;
use crate::movegen;
use crate::search::{Limits, SearchInfo, Searcher, MATE, MATE_IN_MAX};
use crate::types::*;
use eframe::egui::{
    self, Align2, Color32, FontData, FontDefinitions, FontFamily, FontId, Pos2, Rect, Sense, Stroke,
    StrokeKind, Vec2,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

const LIGHT: Color32 = Color32::from_rgb(240, 217, 181);
const DARK: Color32 = Color32::from_rgb(181, 136, 99);
const LAST_MOVE: Color32 = Color32::from_rgba_premultiplied(205, 210, 106, 160);
const SELECTED: Color32 = Color32::from_rgba_premultiplied(20, 85, 30, 140);
const CHECK: Color32 = Color32::from_rgba_premultiplied(200, 40, 40, 150);
const LEGAL_DOT: Color32 = Color32::from_rgba_premultiplied(20, 85, 30, 140);
const CAPTURE_RING: Color32 = Color32::from_rgb(180, 40, 40);
const ILLEGAL_DOT: Color32 = Color32::from_rgba_premultiplied(180, 90, 20, 160);
const PIECE_FONT: &str = "chess-pieces";

#[derive(Clone, Debug)]
pub struct GuiOptions {
    pub fen: String,
    pub human_white: bool,
}

impl Default for GuiOptions {
    fn default() -> Self {
        Self {
            fen: START_FEN.to_string(),
            human_white: true,
        }
    }
}

pub fn run(options: GuiOptions) {
    let native = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1180.0, 780.0])
            .with_min_inner_size([960.0, 680.0])
            .with_title("ChessEngine"),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    if let Err(err) = eframe::run_native(
        "ChessEngine",
        native,
        Box::new(move |cc| {
            install_fonts(&cc.egui_ctx);
            Ok(Box::new(ChessGui::new(options)))
        }),
    ) {
        eprintln!("gui failed: {err}");
        std::process::exit(1);
    }
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\seguisym.ttf") {
        fonts
            .font_data
            .insert(PIECE_FONT.to_owned(), Arc::new(FontData::from_owned(bytes)));
        fonts
            .families
            .insert(FontFamily::Name(PIECE_FONT.into()), vec![PIECE_FONT.to_owned()]);
    }
    ctx.set_fonts(fonts);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlayMode {
    HumanVsEngine,
    HumanVsHuman,
    EngineVsEngine,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GenMode {
    Legal,
    PseudoLegal,
    Captures,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GameStatus {
    Playing,
    Checkmate { winner: Color },
    Stalemate,
    DrawFifty,
    DrawRepetition,
    DrawMaterial,
}

struct EngineJob {
    stop: Arc<AtomicBool>,
    rx: Receiver<SearchInfo>,
    handle: JoinHandle<()>,
}

struct ChessGui {
    board: Board,
    hashes: Vec<u64>,
    played: Vec<Move>,
    snapshots: Vec<Board>,
    selected: Option<Square>,
    last_move: Option<Move>,
    hover_move: Option<Move>,
    pending_promo: Option<(Square, Square)>,
    flipped: bool,
    play_mode: PlayMode,
    human_color: Color,
    gen_mode: GenMode,
    show_all_generated: bool,
    think_ms: u64,
    fen_input: String,
    fen_error: Option<String>,
    status: GameStatus,
    job: Option<EngineJob>,
    last_search: Option<SearchInfo>,
}

impl ChessGui {
    fn new(options: GuiOptions) -> Self {
        let board = Board::from_fen(&options.fen).unwrap_or_else(|_| Board::startpos());
        let human_color = if options.human_white {
            Color::White
        } else {
            Color::Black
        };
        let mut gui = Self {
            hashes: vec![board.hash()],
            snapshots: vec![board],
            board,
            played: Vec::new(),
            selected: None,
            last_move: None,
            hover_move: None,
            pending_promo: None,
            flipped: human_color == Color::Black,
            play_mode: PlayMode::HumanVsEngine,
            human_color,
            gen_mode: GenMode::Legal,
            show_all_generated: true,
            think_ms: 800,
            fen_input: board.to_fen(),
            fen_error: None,
            status: GameStatus::Playing,
            job: None,
            last_search: None,
        };
        gui.refresh_status();
        gui
    }

    fn generated(&self) -> MoveList {
        let mut list = MoveList::new();
        match self.gen_mode {
            GenMode::Legal => list = movegen::legal_moves(&self.board),
            GenMode::PseudoLegal => movegen::generate(&self.board, &mut list, false),
            GenMode::Captures => movegen::generate(&self.board, &mut list, true),
        }
        list
    }

    fn legal(&self) -> MoveList {
        movegen::legal_moves(&self.board)
    }

    fn is_legal(&self, m: Move) -> bool {
        self.board.try_make(m).is_some()
    }

    fn human_to_move(&self) -> bool {
        if self.status != GameStatus::Playing || self.job.is_some() {
            return false;
        }
        match self.play_mode {
            PlayMode::HumanVsHuman => true,
            PlayMode::EngineVsEngine => false,
            PlayMode::HumanVsEngine => self.board.side() == self.human_color,
        }
    }

    fn engine_to_move(&self) -> bool {
        if self.status != GameStatus::Playing || self.job.is_some() {
            return false;
        }
        match self.play_mode {
            PlayMode::HumanVsHuman => false,
            PlayMode::EngineVsEngine => true,
            PlayMode::HumanVsEngine => self.board.side() != self.human_color,
        }
    }

    fn refresh_status(&mut self) {
        self.status = game_status(&self.board, &self.hashes);
        self.fen_input = self.board.to_fen();
        self.selected = None;
        self.pending_promo = None;
        self.hover_move = None;
    }

    fn stop_engine(&mut self) {
        if let Some(job) = self.job.take() {
            job.stop.store(true, Ordering::Relaxed);
            let _ = job.handle.join();
        }
    }

    fn reset_to(&mut self, board: Board) {
        self.stop_engine();
        self.board = board;
        self.hashes = vec![board.hash()];
        self.snapshots = vec![board];
        self.played.clear();
        self.last_move = None;
        self.last_search = None;
        self.fen_error = None;
        self.refresh_status();
    }

    fn apply_move(&mut self, m: Move) {
        let Some(next) = self.board.try_make(m) else {
            return;
        };
        self.board = next;
        self.hashes.push(next.hash());
        self.snapshots.push(next);
        self.played.push(m);
        self.last_move = Some(m);
        self.refresh_status();
    }

    fn undo(&mut self) {
        self.stop_engine();
        if self.played.is_empty() {
            return;
        }
        let plies = if self.play_mode == PlayMode::HumanVsEngine && self.played.len() >= 2 {
            2
        } else {
            1
        };
        for _ in 0..plies {
            if self.played.is_empty() {
                break;
            }
            self.played.pop();
            self.snapshots.pop();
            self.hashes.pop();
        }
        self.board = *self.snapshots.last().unwrap();
        self.last_move = self.played.last().copied();
        self.last_search = None;
        self.refresh_status();
    }

    fn start_engine(&mut self, ctx: &egui::Context) {
        if !self.engine_to_move() {
            return;
        }
        let board = self.board;
        let history = self.hashes.clone();
        let think_ms = self.think_ms;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        let handle = thread::spawn(move || {
            let mut searcher = Searcher::new(16, Arc::clone(&stop_flag));
            let limits = Limits {
                movetime: Some(think_ms),
                ..Limits::default()
            };
            let info = searcher.go(&board, &history, &limits, true);
            let _ = tx.send(info);
            ctx.request_repaint();
        });
        self.job = Some(EngineJob { stop, rx, handle });
    }

    fn poll_engine(&mut self) {
        let Some(job) = &self.job else {
            return;
        };
        match job.rx.try_recv() {
            Ok(info) => {
                if let Some(job) = self.job.take() {
                    let _ = job.handle.join();
                }
                self.last_search = Some(info);
                if !info.best.is_null() {
                    self.apply_move(info.best);
                }
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                if let Some(job) = self.job.take() {
                    let _ = job.handle.join();
                }
            }
        }
    }

    fn try_play_from_to(&mut self, from: Square, to: Square) {
        let legal = self.legal();
        let matches: Vec<Move> = legal
            .as_slice()
            .iter()
            .copied()
            .filter(|m| m.from() == from && m.to() == to)
            .collect();
        if matches.is_empty() {
            return;
        }
        if matches.iter().any(|m| m.is_promotion()) {
            self.pending_promo = Some((from, to));
            return;
        }
        self.apply_move(matches[0]);
    }

    fn on_square_click(&mut self, sq: Square) {
        if !self.human_to_move() {
            if let Some(piece) = self.board.piece_at(sq) {
                if piece.color == self.board.side() {
                    self.selected = Some(sq);
                }
            } else {
                self.selected = None;
            }
            return;
        }
        if let Some(from) = self.selected {
            if from == sq {
                self.selected = None;
                return;
            }
            let dest_is_own = self
                .board
                .piece_at(sq)
                .is_some_and(|p| p.color == self.board.side());
            if dest_is_own {
                self.selected = Some(sq);
                return;
            }
            self.try_play_from_to(from, sq);
            if self.pending_promo.is_none() {
                self.selected = None;
            }
            return;
        }
        if self
            .board
            .piece_at(sq)
            .is_some_and(|p| p.color == self.board.side())
        {
            self.selected = Some(sq);
        }
    }

    fn load_fen(&mut self) {
        match Board::from_fen(self.fen_input.trim()) {
            Ok(board) => self.reset_to(board),
            Err(err) => self.fen_error = Some(err),
        }
    }
}

impl eframe::App for ChessGui {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_engine();
        let ctx = ui.ctx().clone();
        if self.engine_to_move() {
            self.start_engine(&ctx);
        }
        if self.job.is_some() {
            ctx.request_repaint();
        }

        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("ChessEngine");
                ui.separator();
                if ui.button("New game").clicked() {
                    self.reset_to(Board::startpos());
                    self.flipped = self.human_color == Color::Black;
                }
                if ui.button("Undo").clicked() {
                    self.undo();
                }
                if ui.button("Flip board").clicked() {
                    self.flipped = !self.flipped;
                }
                ui.separator();
                ui.label(status_text(self.status, self.board.side(), self.job.is_some()));
            });
        });

        egui::Panel::left("controls")
            .default_size(250.0)
            .show(ui, |ui| {
                ui.heading("Game");
                ui.radio_value(&mut self.play_mode, PlayMode::HumanVsEngine, "Human vs engine");
                ui.radio_value(&mut self.play_mode, PlayMode::HumanVsHuman, "Human vs human");
                ui.radio_value(&mut self.play_mode, PlayMode::EngineVsEngine, "Engine vs engine");
                ui.horizontal(|ui| {
                    ui.label("Play as");
                    if ui
                        .selectable_label(self.human_color == Color::White, "White")
                        .clicked()
                    {
                        self.human_color = Color::White;
                        self.flipped = false;
                    }
                    if ui
                        .selectable_label(self.human_color == Color::Black, "Black")
                        .clicked()
                    {
                        self.human_color = Color::Black;
                        self.flipped = true;
                    }
                });
                ui.add(egui::Slider::new(&mut self.think_ms, 100..=5000).text("engine ms"));
                ui.separator();
                ui.heading("Position");
                ui.label(format!(
                    "{} to move    eval {}",
                    color_name(self.board.side()),
                    format_eval(eval::evaluate(&self.board), self.board.side())
                ));
                if self.board.in_check() {
                    ui.colored_label(Color32::from_rgb(200, 60, 60), "Check");
                }
                ui.label(format!("Halfmove clock: {}", self.board.halfmove()));
                ui.separator();
                ui.label("FEN");
                ui.text_edit_singleline(&mut self.fen_input);
                if ui.button("Load FEN").clicked() {
                    self.load_fen();
                }
                if let Some(err) = &self.fen_error {
                    ui.colored_label(Color32::from_rgb(200, 60, 60), err);
                }
                ui.separator();
                ui.heading("Last search");
                if let Some(info) = self.last_search {
                    ui.label(format!("best {}", info.best));
                    ui.label(format!("score {}", format_score(info.score)));
                    ui.label(format!(
                        "depth {}   nodes {}   {} ms",
                        info.depth, info.nodes, info.time_ms
                    ));
                } else {
                    ui.label("No search yet");
                }
                ui.separator();
                ui.heading("Played");
                egui::ScrollArea::vertical()
                    .id_salt("played")
                    .max_height(180.0)
                    .show(ui, |ui| {
                        ui.label(format_played(&self.played));
                    });
            });

        egui::Panel::right("movegen")
            .default_size(280.0)
            .show(ui, |ui| {
                ui.heading("Generated moves");
                ui.radio_value(&mut self.gen_mode, GenMode::Legal, "Legal");
                ui.radio_value(&mut self.gen_mode, GenMode::PseudoLegal, "Pseudo-legal");
                ui.radio_value(&mut self.gen_mode, GenMode::Captures, "Captures / promotions");
                ui.checkbox(&mut self.show_all_generated, "Highlight every generated move");
                let generated = self.generated();
                let legal = self.legal();
                ui.label(format!(
                    "{} generated    {} legal",
                    generated.len(),
                    legal.len()
                ));
                if let Some(from) = self.selected {
                    ui.label(format!("Selected {}", square_name(from)));
                } else {
                    ui.label("Click a piece to filter its moves");
                }
                ui.separator();
                self.hover_move = None;
                egui::ScrollArea::vertical().id_salt("generated").show(ui, |ui| {
                    for &m in generated.as_slice() {
                        if let Some(from) = self.selected {
                            if m.from() != from {
                                continue;
                            }
                        }
                        let legal_move = self.is_legal(m);
                        let label = format!("{}   {}", m.to_uci(), move_kind(m));
                        let text = if legal_move {
                            egui::RichText::new(label)
                        } else {
                            egui::RichText::new(format!("{label}   illegal")).color(Color32::from_rgb(190, 90, 40))
                        };
                        let response = ui.selectable_label(self.hover_move == Some(m), text);
                        if response.hovered() {
                            self.hover_move = Some(m);
                        }
                        if response.clicked() && legal_move && self.human_to_move() {
                            self.apply_move(m);
                        }
                    }
                });
            });

        egui::CentralPanel::default().show(ui, |ui| {
            self.draw_board(ui);
        });

        self.promotion_dialog(&ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop_engine();
    }
}

impl ChessGui {
    fn draw_board(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let label = 18.0;
        let board_px = (avail.x - label).min(avail.y - label).max(320.0);
        let sq = board_px / 8.0;
        let (response, painter) =
            ui.allocate_painter(Vec2::new(board_px + label, board_px + label), Sense::click());
        let rect = Rect::from_min_size(
            response.rect.min + Vec2::new(label, 0.0),
            Vec2::splat(board_px),
        );
        let generated = self.generated();
        let highlight_from = self.hover_move.map(Move::from).or(self.selected);

        for rank in 0..8u8 {
            for file in 0..8u8 {
                let sq_idx = rank * 8 + file;
                let cell = square_rect(rect, sq, file, rank, self.flipped);
                let dark = (file + rank) % 2 == 0;
                painter.rect_filled(cell, 0.0, if dark { DARK } else { LIGHT });

                if self.last_move.is_some_and(|m| m.from() == sq_idx || m.to() == sq_idx) {
                    painter.rect_filled(cell, 0.0, LAST_MOVE);
                }
                if self.selected == Some(sq_idx) {
                    painter.rect_filled(cell, 0.0, SELECTED);
                }
                if self.board.in_check() && sq_idx == self.board.king_sq(self.board.side()) {
                    painter.rect_filled(cell, 0.0, CHECK);
                }

                if let Some(piece) = self.board.piece_at(sq_idx) {
                    paint_piece(&painter, cell, piece);
                }
            }
        }

        let label_font = FontId::proportional(13.0);
        let label_color = Color32::from_rgb(90, 90, 90);
        for i in 0..8u8 {
            let file = if self.flipped { 7 - i } else { i };
            let rank = if self.flipped { i } else { 7 - i };
            painter.text(
                Pos2::new(rect.left() + (i as f32 + 0.5) * sq, rect.bottom() + label * 0.55),
                Align2::CENTER_CENTER,
                ((b'a' + file) as char).to_string(),
                label_font.clone(),
                label_color,
            );
            painter.text(
                Pos2::new(rect.left() - label * 0.5, rect.top() + (i as f32 + 0.5) * sq),
                Align2::CENTER_CENTER,
                ((b'1' + rank) as char).to_string(),
                label_font.clone(),
                label_color,
            );
        }

        for &m in generated.as_slice() {
            let show = self.show_all_generated
                || highlight_from == Some(m.from())
                || self.hover_move == Some(m);
            if !show {
                continue;
            }
            if let Some(from) = highlight_from {
                if m.from() != from && self.hover_move != Some(m) && !self.show_all_generated {
                    continue;
                }
            }
            if self.hover_move == Some(m) || highlight_from == Some(m.from()) || self.show_all_generated {
                let to = square_rect(
                    rect,
                    sq,
                    file_of(m.to()),
                    rank_of(m.to()),
                    self.flipped,
                );
                let legal_move = self.is_legal(m);
                if m.is_capture() {
                    painter.circle_stroke(
                        to.center(),
                        sq * 0.42,
                        Stroke::new(3.0, if legal_move { CAPTURE_RING } else { ILLEGAL_DOT }),
                    );
                } else {
                    painter.circle_filled(
                        to.center(),
                        sq * 0.14,
                        if legal_move { LEGAL_DOT } else { ILLEGAL_DOT },
                    );
                }
            }
        }

        if let Some(m) = self.hover_move {
            let from = square_rect(rect, sq, file_of(m.from()), rank_of(m.from()), self.flipped);
            painter.rect_stroke(from, 0.0, Stroke::new(2.0, Color32::from_rgb(40, 90, 180)), StrokeKind::Inside);
        }

        if response.clicked() {
            if let Some(pos) = response.interact_pointer_pos() {
                if let Some(sq_idx) = square_at(rect, sq, pos, self.flipped) {
                    self.on_square_click(sq_idx);
                }
            }
        }
    }

    fn promotion_dialog(&mut self, ctx: &egui::Context) {
        let Some((from, to)) = self.pending_promo else {
            return;
        };
        egui::Window::new("Promote")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label("Choose a promotion piece");
                ui.horizontal(|ui| {
                    for (kind, name) in [
                        (PieceType::Queen, "Queen"),
                        (PieceType::Rook, "Rook"),
                        (PieceType::Bishop, "Bishop"),
                        (PieceType::Knight, "Knight"),
                    ] {
                        if ui.button(name).clicked() {
                            if let Some(m) = self.legal().as_slice().iter().copied().find(|m| {
                                m.from() == from && m.to() == to && m.promotion() == Some(kind)
                            }) {
                                self.apply_move(m);
                            }
                            self.pending_promo = None;
                            self.selected = None;
                        }
                    }
                });
                if ui.button("Cancel").clicked() {
                    self.pending_promo = None;
                }
            });
    }
}

fn paint_piece(painter: &egui::Painter, cell: Rect, piece: Piece) {
    let glyph = piece_glyph(piece);
    let color = match piece.color {
        Color::White => Color32::from_rgb(250, 250, 250),
        Color::Black => Color32::from_rgb(25, 25, 25),
    };
    let shadow = match piece.color {
        Color::White => Color32::from_rgb(40, 40, 40),
        Color::Black => Color32::from_rgb(230, 230, 230),
    };
    let font = FontId::new(cell.height() * 0.78, FontFamily::Name(PIECE_FONT.into()));
    painter.text(
        cell.center() + Vec2::new(1.0, 1.0),
        Align2::CENTER_CENTER,
        glyph,
        font.clone(),
        shadow,
    );
    painter.text(cell.center(), Align2::CENTER_CENTER, glyph, font, color);
}

fn piece_glyph(piece: Piece) -> &'static str {
    match (piece.color, piece.kind) {
        (Color::White, PieceType::King) => "♔",
        (Color::White, PieceType::Queen) => "♕",
        (Color::White, PieceType::Rook) => "♖",
        (Color::White, PieceType::Bishop) => "♗",
        (Color::White, PieceType::Knight) => "♘",
        (Color::White, PieceType::Pawn) => "♙",
        (Color::Black, PieceType::King) => "♚",
        (Color::Black, PieceType::Queen) => "♛",
        (Color::Black, PieceType::Rook) => "♜",
        (Color::Black, PieceType::Bishop) => "♝",
        (Color::Black, PieceType::Knight) => "♞",
        (Color::Black, PieceType::Pawn) => "♟",
    }
}

fn square_rect(board: Rect, sq: f32, file: u8, rank: u8, flipped: bool) -> Rect {
    let col = if flipped { 7 - file } else { file };
    let row = if flipped { rank } else { 7 - rank };
    let min = Pos2::new(board.left() + col as f32 * sq, board.top() + row as f32 * sq);
    Rect::from_min_size(min, Vec2::splat(sq))
}

fn square_at(board: Rect, sq: f32, pos: Pos2, flipped: bool) -> Option<Square> {
    if !board.contains(pos) {
        return None;
    }
    let col = ((pos.x - board.left()) / sq).floor() as i32;
    let row = ((pos.y - board.top()) / sq).floor() as i32;
    if !(0..8).contains(&col) || !(0..8).contains(&row) {
        return None;
    }
    let file = if flipped { 7 - col } else { col } as u8;
    let rank = if flipped { row } else { 7 - row } as u8;
    Some(rank * 8 + file)
}

fn game_status(board: &Board, hashes: &[u64]) -> GameStatus {
    let legal = movegen::legal_moves(board);
    if legal.is_empty() {
        return if board.in_check() {
            GameStatus::Checkmate {
                winner: board.side().flip(),
            }
        } else {
            GameStatus::Stalemate
        };
    }
    if board.halfmove() >= 100 {
        return GameStatus::DrawFifty;
    }
    if hashes.iter().filter(|&&h| h == board.hash()).count() >= 3 {
        return GameStatus::DrawRepetition;
    }
    if board.is_insufficient_material() {
        return GameStatus::DrawMaterial;
    }
    GameStatus::Playing
}

fn status_text(status: GameStatus, side: Color, thinking: bool) -> String {
    match status {
        GameStatus::Playing if thinking => "Engine thinking…".to_string(),
        GameStatus::Playing => format!("{} to move", color_name(side)),
        GameStatus::Checkmate { winner } => format!("Checkmate — {} wins", color_name(winner)),
        GameStatus::Stalemate => "Stalemate".to_string(),
        GameStatus::DrawFifty => "Draw by fifty-move rule".to_string(),
        GameStatus::DrawRepetition => "Draw by repetition".to_string(),
        GameStatus::DrawMaterial => "Draw by insufficient material".to_string(),
    }
}

fn color_name(color: Color) -> &'static str {
    match color {
        Color::White => "White",
        Color::Black => "Black",
    }
}

fn move_kind(m: Move) -> &'static str {
    if m.is_castle() {
        "castle"
    } else if m.is_ep() {
        "en passant"
    } else if m.is_promotion() && m.is_capture() {
        "promo capture"
    } else if m.is_promotion() {
        "promotion"
    } else if m.is_capture() {
        "capture"
    } else if m.is_double_push() {
        "double push"
    } else {
        "quiet"
    }
}

fn format_played(moves: &[Move]) -> String {
    if moves.is_empty() {
        return "No moves yet".to_string();
    }
    let mut out = String::new();
    for (i, m) in moves.iter().enumerate() {
        if i % 2 == 0 {
            out.push_str(&format!("{}. ", i / 2 + 1));
        }
        out.push_str(&m.to_uci());
        out.push(' ');
    }
    out
}

fn format_eval(score: i32, side: Color) -> String {
    let white = if side == Color::White { score } else { -score };
    format!("{:+.2}", white as f32 / 100.0)
}

fn format_score(score: i32) -> String {
    if score.abs() >= MATE_IN_MAX {
        let plies = MATE - score.abs();
        let moves = (plies + 1) / 2;
        if score > 0 {
            format!("mate {moves}")
        } else {
            format!("mate -{moves}")
        }
    } else {
        format!("{score} cp")
    }
}
