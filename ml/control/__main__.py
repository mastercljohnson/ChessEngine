"""Label Stockfish continuations, train the square-control model, and inspect its predictions."""

import argparse
from pathlib import Path

import chess.engine
import torch

from ..core.cli import fraction, nonnegative_int, positive_float, positive_int
from .demo import show_predictions
from .expand import expand_dataset
from .labeling import label_games
from .training import train_model


RUN_DIR = Path("ml/runs")
DEFAULT_DATASET = RUN_DIR / "control-lines.jsonl"
DEFAULT_CHECKPOINT = RUN_DIR / "bitboard-control.pt"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ml.control", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    label = commands.add_parser("label", help="sample PGN positions and record Stockfish continuations")
    label.add_argument("--pgn", nargs="+", required=True, type=Path)
    label.add_argument("--stockfish", help="UCI executable path; defaults to bundled Stockfish or PATH")
    label.add_argument("--out", type=Path, default=DEFAULT_DATASET)
    label.add_argument("--depth", type=positive_int, default=12)
    label.add_argument("--horizon", type=positive_int, default=4, help="future half-moves to average")
    label.add_argument("--positions-per-game", type=positive_int, default=32)
    label.add_argument("--min-ply", type=nonnegative_int, default=8)
    label.add_argument("--max-games", type=positive_int)
    label.add_argument("--seed", type=nonnegative_int, default=42)

    expand = commands.add_parser("expand", help="grow both splits using labels from additional PGN games")
    expand.add_argument("--base", type=Path, default=DEFAULT_DATASET)
    expand.add_argument("--extra", type=Path, required=True)
    expand.add_argument("--out", type=Path, help="defaults to ml/runs/control-lines-<factor>x.jsonl")
    expand.add_argument("--factor", type=positive_int, default=4)
    expand.add_argument("--heldout-fraction", type=fraction, default=0.2, help="original split fraction")
    expand.add_argument("--seed", type=nonnegative_int, default=42, help="original split seed")

    train = commands.add_parser("train", help="fit the model and save a checkpoint")
    train.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    train.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT)
    train.add_argument("--attack-epochs", type=nonnegative_int, default=5)
    train.add_argument("--joint-epochs", type=nonnegative_int, default=25)
    train.add_argument("--batch-size", type=positive_int, default=32)
    train.add_argument("--lr", type=positive_float, default=1e-3)
    train.add_argument("--future-weight", type=positive_float, default=1.0)
    train.add_argument("--heldout-fraction", type=fraction, default=0.2)
    train.add_argument("--seed", type=nonnegative_int, default=42)
    train.add_argument("--threads", type=positive_int, default=2)

    demo = commands.add_parser("demo", help="print predicted grids for one position")
    demo.add_argument("--checkpoint", type=Path, help="checkpoint written by the train command; untrained if omitted")
    demo.add_argument("--fen", help="position to inspect; defaults to the fixed demo position")
    return parser


def run(args: argparse.Namespace) -> None:
    if args.command == "label":
        count, complete = label_games(
            args.pgn, args.out, executable=args.stockfish, depth=args.depth, horizon=args.horizon,
            per_game=args.positions_per_game, min_ply=args.min_ply, max_games=args.max_games,
            seed=args.seed,
        )
        print(f"Wrote {count} positions ({complete} full continuations) to {args.out}")
    elif args.command == "expand":
        output = args.out or DEFAULT_DATASET.with_stem(f"control-lines-{args.factor}x")
        train_count, heldout_count = expand_dataset(
            args.base, args.extra, output, factor=args.factor,
            heldout_fraction=args.heldout_fraction, seed=args.seed,
        )
        print(f"Wrote {train_count} training and {heldout_count} fixed held-out positions to {output}")
    elif args.command == "train":
        torch.set_num_threads(args.threads)
        train_model(
            args.data, args.out, attack_epochs=args.attack_epochs, joint_epochs=args.joint_epochs,
            batch_size=args.batch_size, learning_rate=args.lr, future_weight=args.future_weight,
            heldout_fraction=args.heldout_fraction, seed=args.seed,
        )
        print(f"Wrote trained model to {args.out}")
    else:
        show_predictions(args.checkpoint, args.fen)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, chess.engine.EngineError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
