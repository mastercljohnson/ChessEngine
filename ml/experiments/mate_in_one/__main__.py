"""Fit the chess actor to immediate mates from labeled positions."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import chess
import torch

from ml.core.files import atomic_output
from ml.experiments.self_play.env import legal_actions, mating_actions, observe
from ml.experiments.self_play.model import ACTOR_WIDTHS, PADDING, Actor, masked_policy, pad_actions
from ml.experiments.self_play.training import parameter_count, write_json

from .dataset import DATASET_SEED, EXPANSION_SEED, EXTRA_GROUPS, dataset, symmetry_key

MAX_PLIES = 120  # Match the observation at the root of the self-play pilot.
FORMAT = "chess-mate-in-one-v1"


@dataclass(frozen=True)
class Positions:
    states: torch.Tensor
    legal: torch.Tensor
    mates: torch.Tensor

    def __len__(self) -> int:
        return len(self.states)

    def take(self, index: slice | torch.Tensor) -> "Positions":
        return Positions(self.states[index], self.legal[index], self.mates[index])


def label(fens: Sequence[str]) -> Positions:
    states, actions, mating = [], [], []
    for fen in fens:
        board = chess.Board(fen)
        legal = legal_actions(board)
        mates = mating_actions(board, legal)
        if not any(mates):
            raise ValueError(f"expected a mate in one: {fen}")
        states.append(observe(board, MAX_PLIES, MAX_PLIES))
        actions.append(legal)
        mating.append(mates)
    legal = pad_actions(actions)
    mask = torch.zeros_like(legal, dtype=torch.bool)
    for i, row in enumerate(mating):
        mask[i, :len(row)] = torch.tensor(row)
    return Positions(torch.stack(states), legal, mask)


def mate_log_mass(log_probs: torch.Tensor, mates: torch.Tensor) -> torch.Tensor:
    # Give full credit for a mating move even if another mating move is also legal.
    return log_probs.masked_fill(~mates, -torch.inf).logsumexp(dim=1)


@torch.no_grad()
def metrics(actor: Actor, positions: Positions) -> dict[str, float]:
    uniform = (positions.mates.sum(1) / (positions.legal != PADDING).sum(1)).mean().item()
    mass, top1, nll = [], [], []
    for offset in range(0, len(positions), 256):
        batch = positions.take(slice(offset, offset + 256))
        log_probs = masked_policy(actor(batch.states), batch.legal)
        log_mass = mate_log_mass(log_probs, batch.mates)
        mass.append(log_mass.exp())
        nll.append(-log_mass)
        top1.append(batch.mates.gather(1, log_probs.argmax(dim=1, keepdim=True)).float())
    return {
        "uniform_mate_mass": uniform,
        "mate_mass": torch.cat(mass).mean().item(),
        "top1_mate_rate": torch.cat(top1).mean().item(),
        "negative_log_mate_mass": torch.cat(nll).mean().item(),
    }


def fit(
    train: Positions,
    test: Positions,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float,
    *,
    report_every: int = 128,
    held_out_groups: dict[str, Positions] | None = None,
    actor_widths: tuple[int, int] = ACTOR_WIDTHS,
) -> tuple[Actor, list[dict]]:
    torch.manual_seed(seed)
    actor = Actor(actor_widths)
    optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate)
    rng = torch.Generator().manual_seed(seed)

    def snapshot(step: int) -> dict:
        row = {"update": step, "train": metrics(actor, train), "held_out": metrics(actor, test)}
        if held_out_groups and step in (0, updates):
            row["held_out_by_family"] = {
                name: metrics(actor, positions) for name, positions in held_out_groups.items()
            }
        return row

    trace = [snapshot(0)]
    step = 0
    while step < updates:
        for indices in torch.randperm(len(train), generator=rng).split(batch_size):
            batch = train.take(indices)
            log_probs = masked_policy(actor(batch.states), batch.legal)
            loss = -mate_log_mass(log_probs, batch.mates).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at update {step + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            if step % report_every == 0 or step == updates:
                trace.append(snapshot(step))
            if step == updates:
                break
    return actor.eval(), trace


def save_actor(path: Path, actor: Actor, seed: int) -> None:
    with atomic_output(path) as temporary:
        torch.save({
            "format": FORMAT,
            "actor": actor.state_dict(),
            "actor_widths": actor.widths,
            "seed": seed,
        }, temporary)


def load_actor(path: Path) -> Actor:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT:
        raise ValueError(f"unsupported mate-in-one checkpoint format in {path}")
    first, second = checkpoint.get("actor_widths", ACTOR_WIDTHS)
    actor = Actor((first, second))
    actor.load_state_dict(checkpoint["actor"])
    return actor.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("diverse", "classic"), default="diverse")
    parser.add_argument(
        "--extra-groups", type=int,
        help=f"new training groups per diverse family (default {EXTRA_GROUPS}; double for the two harder families)",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    parser.add_argument("--updates", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--actor-widths", type=int, nargs=2, metavar=("FIRST", "SECOND"), default=ACTOR_WIDTHS,
        help="actor hidden widths (default: 128 64)",
    )
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--report-every", type=int, default=512)
    parser.add_argument("--augment", action="store_true", help="include rule-preserving training symmetries")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.report_every) < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("updates, batch size, reporting interval, and learning rate must be positive and finite")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("seeds must be distinct")
    first, second = args.actor_widths
    actor_widths = (first, second)
    if min(actor_widths) < 1:
        parser.error("--actor-widths must be positive")
    diverse = args.dataset == "diverse"
    extra_groups = args.extra_groups
    if extra_groups is None:
        extra_groups = EXTRA_GROUPS if diverse else 0
    if extra_groups < 0 or (extra_groups and not diverse):
        parser.error("--extra-groups must be nonnegative and requires the diverse dataset for expansion")
    torch.set_num_threads(1)
    name = args.dataset
    if extra_groups:
        name += f"-expanded-{extra_groups}"
    if args.augment:
        name += "-augmented"
    if actor_widths != ACTOR_WIDTHS:
        name += f"-{first}x{second}"
    out = args.out or Path("ml/runs/mate-in-one") / name
    data = dataset(diverse=diverse, augment=args.augment, extra_groups=extra_groups)
    test_fens = tuple(fen for family in data.held_out.values() for fen in family) or data.legacy
    print(
        f"{name}: {len(data.train)} training positions, {len(test_fens)} primary held out, "
        f"actor {first}x{second}, {args.updates} updates per seed",
        flush=True,
    )
    train = label(data.train)
    test = label(test_fens)
    # Slice the already-encoded primary set into families, and evaluate the old
    # benchmark separately to keep the prior results directly comparable.
    held_out_groups = {}
    offset = 0
    for name, fens in data.held_out.items():
        held_out_groups[name] = test.take(slice(offset, offset + len(fens)))
        offset += len(fens)
    if data.held_out:
        held_out_groups["legacy"] = label(data.legacy)
    summary = {
        "format": FORMAT,
        "dataset": args.dataset,
        "actor_widths": actor_widths,
        "dataset_seed": DATASET_SEED if data.held_out else None,
        "expansion_seed": EXPANSION_SEED if extra_groups else None,
        "extra_training_groups_by_family": data.extra_groups_by_family,
        "train_positions": len(train),
        "held_out_positions": len(test),
        "train_symmetry_groups": len({symmetry_key(fen) for fen in data.train}),
        "held_out_symmetry_groups": len({symmetry_key(fen) for fen in test_fens}),
        "train_positions_by_family": data.train_by_family,
        "held_out_positions_by_family": {"legacy": len(data.legacy), **{
            name: len(fens) for name, fens in data.held_out.items()
        }},
        "augmented": args.augment,
        "settings": {
            "updates": args.updates,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "report_every": args.report_every,
        },
        "runs": [],
    }
    for seed in args.seeds:
        wall_start, cpu_start = perf_counter(), process_time()
        actor, trace = fit(
            train, test, seed, args.updates, args.batch_size, args.learning_rate,
            report_every=args.report_every, held_out_groups=held_out_groups, actor_widths=actor_widths,
        )
        wall_seconds, cpu_seconds = perf_counter() - wall_start, process_time() - cpu_start
        summary["actor_parameters"] = parameter_count(actor)
        summary["runs"].append({
            "seed": seed, "trace": trace, "fit_wall_seconds": wall_seconds, "fit_cpu_seconds": cpu_seconds,
        })
        save_actor(out / f"seed-{seed}.pt", actor, seed)
        print(
            f"Seed {seed}: training mate probability {trace[-1]['train']['mate_mass']:.1%}; "
            f"held out {trace[0]['held_out']['mate_mass']:.1%} -> "
            f"{trace[-1]['held_out']['mate_mass']:.1%}, "
            f"top-1 {trace[-1]['held_out']['top1_mate_rate']:.1%}; {cpu_seconds:.1f} CPU s",
            flush=True,
        )
    summary["means"] = {
        stage: {
            split: {
                metric: mean(run["trace"][index][split][metric] for run in summary["runs"])
                for metric in summary["runs"][0]["trace"][index][split]
            }
            for split in ("train", "held_out")
        }
        for stage, index in (("initial", 0), ("final", -1))
    }
    if held_out_groups:
        summary["means_by_held_out_family"] = {
            stage: {
                family: {
                    metric: mean(
                        run["trace"][index]["held_out_by_family"][family][metric]
                        for run in summary["runs"]
                    )
                    for metric in summary["runs"][0]["trace"][index]["held_out_by_family"][family]
                }
                for family in held_out_groups
            }
            for stage, index in (("initial", 0), ("final", -1))
        }
    path = out / "metrics.json"
    write_json(path, summary)
    print(f"Results written to {path}", flush=True)


if __name__ == "__main__":
    main()
