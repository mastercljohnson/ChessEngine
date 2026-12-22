# ChessEngine

A small UCI chess engine in Rust, plus the tools needed to play it and test it.

## Build

Rust is installed with the GNU toolchain. The MinGW linker must be on `PATH`.

```powershell
.\scripts\build.ps1
```

The binary is `target\release\engine.exe`. With no arguments it speaks UCI on stdin/stdout.

## Play

```powershell
.\scripts\play.ps1
```

In Cute Chess: **Tools → Settings → Engines → Add**. Set the command to `target\release\engine.exe` and the protocol to UCI. Stockfish is at `tools\stockfish\stockfish\stockfish-windows-x86-64-universal.exe`.

To play in the built-in board instead, pass the optional GUI flag. Click a piece to see its generated moves, or use the right-hand list to inspect legal, pseudo-legal, and capture generation:

```powershell
.\scripts\gui.ps1
.\target\release\engine.exe --gui
.\target\release\engine.exe gui --black
```

## Test move generation

```powershell
.\scripts\perft.ps1
```

This checks published perft counts. A single position:

```powershell
.\target\release\engine.exe perft 5
.\target\release\engine.exe perft 4 "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
```

## Play a match

Stockfish at skill level 0 is a weak but consistent opponent. Raise `-Skill` as the engine gets stronger. Games are saved under `games\`.

```powershell
.\scripts\match.ps1 -Games 20 -Skill 0 -Time "5+0.05"
```

To compare two builds of this engine, pass both paths:

```powershell
.\scripts\match.ps1 -Engine .\target\release\engine.exe -Opponent .\old-engine.exe -Games 40
```

## Layout

- `engine\src\board.rs`, `movegen.rs`: bitboard position and legal moves
- `engine\src\search.rs`: alpha-beta search
- `engine\src\eval.rs`: material and piece-square tables. Replace `evaluate` when you have your own evaluator.
- `engine\src\uci.rs`: UCI loop
- `engine\src\gui.rs`: optional visual board (`--gui`)
- `tools\`: Cute Chess, fastchess, Stockfish, and an opening book
