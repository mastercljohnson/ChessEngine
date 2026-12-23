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

## Python bitboard MLP

`ml\core\` holds reusable pieces: board encoding, attack grids, a configurable `BitboardMLP`, PGN sampling, Stockfish lookup, game-level splits, and CLI helpers. Each experiment lives in its own package; `ml\control\` is the square-control experiment described below.

The standalone prototype takes 12 unsigned 64-bit bitboards: white `P N B R Q K`, then black `p n b r q k`. `ml.core.encoding.encode_bitboards` expands them into a float32 tensor of shape `[12, 8, 8]`. Both input and output tensors use row 0 for rank 1 and column 0 for file a, matching the engine's bit numbering. The input describes only piece placement, not side to move, castling rights, or en passant.

`ml.control.model.new_model()` builds a `BitboardMLP` that takes one position or a batch of stacked positions and returns `[batch, 3, 8, 8]`. The first two channels predict White and Black attacks on the current board (logits, not legal move destinations). The third predicts signed future control over a fixed horizon: positive is more White attacks, negative is more Black attacks. It does not measure centipawns or the strategic value of a square. The demo prints rank 8 at the top and uses seeded, untrained weights unless given a checkpoint.

From the repository root in PowerShell, with 64-bit Python (tested on Python 3.14):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -r ml/requirements.txt
.\.venv\Scripts\python.exe -m ml.control demo
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -t . -v
```

The model does not run inside the Rust engine and requires no changes to the Rust build.

### Train the attack and future-control grids

Pick a standard-chess PGN with at least two games, such as a match from `scripts/match.ps1`. Replace the example PGN path with your file:

```powershell
.\.venv\Scripts\python.exe -m ml.control label --pgn games/match-YYYYMMDD-HHMMSS.pgn --depth 12 --horizon 4
.\.venv\Scripts\python.exe -m ml.control train
.\.venv\Scripts\python.exe -m ml.control demo --checkpoint ml/runs/bitboard-control.pt
```

`label` uses PGN moves only to reach the starting positions. For each one it asks Stockfish for a principal variation (its preferred line for both sides), saving the starting FEN and up to `--horizon` half-moves in `ml/runs/control-lines.jsonl`. It defaults to the bundled Windows Stockfish or `stockfish` on `PATH`; use `--stockfish` to override. You can pass multiple files after `--pgn`. Rerunning training does not rerun Stockfish.

The training targets for the first two grids are exact attacks on the starting board, including defended friendly pieces and attacks by pinned pieces. For the third grid, the trainer replays each saved line and averages `White attacks − Black attacks` per square over the board *after* each half-move. Short lines still train the current attack maps but are excluded from the fixed-horizon future loss. The original model receives only piece placement, so it cannot distinguish positions that differ only by turn, castling rights, en passant, or game history.

`train` holds out entire games and skips duplicate piece placements. By default it trains the attack outputs for five epochs, then trains all three for another 25. `--joint-epochs 0` produces an attack-only checkpoint. The report includes held-out attack F1 and future-grid MSE versus the baseline that predicts current net attacks will stay unchanged. `ml.control demo --checkpoint ... --fen "..."` displays predictions for a supplied position without running Stockfish.

### Expand a training and validation split

Label a PGN of **new games** with the same Stockfish version, depth, and horizon as the original dataset. Supply more candidate games than the expansion needs so it can skip games with too few distinct positions:

```powershell
.\.venv\Scripts\python.exe -m ml.control label --pgn games/control-expansion-4x.pgn --depth 12 --horizon 4 --positions-per-game 42 --out ml/runs/control-lines-extra.jsonl
.\.venv\Scripts\python.exe -m ml.control expand --extra ml/runs/control-lines-extra.jsonl
.\.venv\Scripts\python.exe -m ml.control train --data ml/runs/control-lines-4x.jsonl --out ml/runs/bitboard-control-4x.pt
```

By default, `expand` preserves the original rows and their game assignments, then quadruples the game and position counts in each split. It saves the validation game IDs in the expanded dataset so retraining won't reshuffle them. If the original run used a nondefault seed or held-out fraction, pass those settings to `expand` to preserve its split. The original dataset and checkpoint stay unchanged.

## Chess self-play with split critics

The CPU PyTorch experiment in `ml/experiments/self_play` uses `python-chess` for standard chess rules, including automatic draws. A masked actor samples only legal moves, with distinct actions for each promotion. The observation includes piece planes, side to move, castling rights, en passant, and draw and ply-budget features. Both players use the same frozen actor for each training batch.

The critics predict win and loss separately from the mover's perspective. At episode end a win pays `+1`, a loss `-1`, and a draw `0`. The configurable ply cap also pays `0` and is logged separately. The actor uses the final outcome minus the detached baseline `P(win) - P(loss)`. The actor has its own network in both variants. `shared` uses one critic feature stack with two outputs; `independent` uses two smaller, disjoint critic stacks with nearly the same total number of parameters.

```powershell
.\.venv\Scripts\python.exe -m ml.experiments.self_play train --layout independent --seed 11
.\.venv\Scripts\python.exe -m ml.experiments.self_play compare --seeds 11 23 37 --updates 32 --games-per-update 16 --max-plies 120 --out ml/runs/self-play-comparison
.\.venv\Scripts\python.exe -m ml.experiments.self_play eval ml/runs/self-play-comparison/independent/seed-11/checkpoint.pt
```

`compare` trains the shared layout first, then the independent layout, with the same actor initialization per seed and matched rollout settings. A quarter of training games start from the standard position; the others start from seeded queen or rook mating positions to obtain more decisive outcomes without changing the reward. The policies can diverge after training starts, so paired seeds do not imply identical trajectories. Evaluation uses disjoint endgame starts, plays both colors against a uniform-legal opponent and against the other layout, and reports standard-start games separately. It also measures how much probability the policy assigns to immediate mates on the held-out endgames.

The runner writes a checkpoint and per-update `metrics.json` for each seed and layout, plus `comparison.json` with the aggregate results. Critic error is tracked on the same fixed set of held-out games generated by a uniform-legal policy: Brier error for each head and mean squared error for the signed baseline, including a decisive-only slice. The report counts per-update increases of at least `0.02` and records the largest increase for each metric. The probe measures stability on fixed targets, not calibration to the evolving self-play policy. A short run dominated by caps or draws does not establish full-game chess strength.

### Mate-in-one capacity diagnostic

Train the same actor with direct supervision. All legal mating moves count as correct: the loss is the negative log of the total probability assigned to them. This diagnostic uses neither a critic nor self-play rewards and does not change self-play checkpoints.

The default experiment runs 4,096 optimizer updates per seed and adds synthetic positions from six families: queen endgames, rook endgames, pairs of heavy pieces, minor-piece support, opposing material, and positions with pawns. Both colors are represented. It reports 384 new held-out positions by family and keeps the original 48 held-out positions as a separate benchmark. Training excludes symmetry-equivalent test boards. `--augment` adds rule-preserving symmetries of training positions: rotations and reflections for pawnless boards, and file reflection for boards with pawns.

By default, the diverse dataset includes 2,048 additional symmetry-distinct training groups. It adds 256 groups to each family and 512 each to opposing-material and pawn positions, the two hardest families in the pilot. Both holdouts are frozen before the additions are generated. `--extra-groups 128` reproduces the smaller expansion and `--extra-groups 0` the unexpanded diverse dataset. Increasing the option retains the prior training groups and adds more distinct boards, not just more transformed copies.

The default actor still uses hidden widths of `128 64`. Use `--actor-widths 256 128` to test a wider actor without changing the observation, move encoding, or legal mask. Width is saved in checkpoints, and wider runs have a separate default output directory. For the width comparison, use the same `--extra-groups`, seeds, and update budget for both actors.

```powershell
.\.venv\Scripts\python.exe -m ml.experiments.mate_in_one --augment
.\.venv\Scripts\python.exe -m ml.experiments.mate_in_one --augment --actor-widths 256 128
.\.venv\Scripts\python.exe -m ml.experiments.mate_in_one --augment --extra-groups 128 --actor-widths 256 128
.\.venv\Scripts\python.exe -m ml.experiments.mate_in_one --dataset classic --augment --updates 768 --report-every 128 --out ml/runs/mate-in-one/classic-reproduction
```

Each command saves an actor checkpoint per seed and a `metrics.json` with training and held-out mate probability, top-1 mate rate, log loss, the uniform-legal baseline, and fit CPU and wall time. The result measures tactical learning on these positions, not full-game strength.

## Layout

- `engine\src\board.rs`, `movegen.rs`: bitboard position and legal moves
- `engine\src\search.rs`: alpha-beta search
- `engine\src\eval.rs`: material and piece-square tables. Replace `evaluate` when you have your own evaluator.
- `engine\src\uci.rs`: UCI loop
- `engine\src\gui.rs`: optional visual board (`--gui`)
- `ml\core\`: reusable PyTorch and python-chess building blocks for experiments
- `ml\control\`: square-control experiment (`python -m ml.control label | expand | train | demo`)
- `ml\experiments\self_play\`: masked actor and two split-critic layouts (`python -m ml.experiments.self_play train | compare | eval`)
- `ml\experiments\mate_in_one\`: direct-supervision diagnostic for the self-play actor
- `ml\tests\`: unit tests for the ML packages
- `ml\runs\`: generated datasets and checkpoints (not committed)
- `tools\`: Cute Chess, fastchess, Stockfish, and an opening book
