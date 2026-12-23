"""Run or compare masked chess self-play experiments on CPU."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

from .env import start_pools
from .model import Actor, LAYOUTS
from .training import (
    Game,
    Settings,
    evaluate,
    examples,
    load_checkpoint,
    mate_in_one_mass,
    outcome_counts,
    play,
    save_checkpoint,
    train,
    write_json,
)

DEFAULT_OUT = Path("ml/runs/self-play")
PROBE_SEED = 782104
PROBE_REPEATS = 6
CLIFF_DELTA = 0.02


def build_probe(fens: tuple[str, ...], max_plies: int) -> tuple[tuple[torch.Tensor, torch.Tensor], dict]:
    games = [Game(fen) for fen in fens for _ in range(PROBE_REPEATS)]
    results = play(games, (None,), max_plies, PROBE_SEED)
    _, states, targets = examples(results)
    return (states, targets), {
        "behavior": "uniform legal",
        "seed": PROBE_SEED,
        "outcomes": outcome_counts(results),
        "positions": len(states),
        "decisive_positions": int(targets.sum().item()),
    }


def run_one(layout: str, seed: int, settings: Settings, out: Path, pools: tuple, probe: tuple) -> dict:
    directory = out / layout / f"seed-{seed}"
    print(f"{layout} seed {seed}: training {settings.updates} updates", flush=True)

    def progress(row: dict) -> None:
        if row["update"] % 6 == 0 or row["update"] == settings.updates:
            print(
                f"  update {row['update']:>3}: "
                f"signed probe MSE={row['probe']['signed_mse']:.4f}, {row['outcomes']}",
                flush=True,
            )

    torch.manual_seed(seed)
    initial_mass = mate_in_one_mass(Actor(), pools[2], settings.max_plies)
    actor, critics, run = train(layout, seed, settings, pools[0], probe, progress)
    save_checkpoint(directory / "checkpoint.pt", actor, critics, seed, settings)
    run["mate_in_one_mass"] = {
        "initial": initial_mass,
        "final": mate_in_one_mass(actor, pools[2], settings.max_plies),
    }
    run["uniform_eval"] = evaluate(actor, None, pools[2], settings.max_plies, seed)
    write_json(directory / "metrics.json", run)
    print(f"  held-out policy vs uniform: {run['uniform_eval']}", flush=True)
    return run


def sum_counts(counts: list[dict[str, int]]) -> dict[str, int]:
    return {key: sum(row[key] for row in counts) for key in counts[0]}


def summarize(runs: list[dict]) -> dict:
    probe_summary = {}
    for metric in runs[0]["trace"][0]["probe"]:
        series = [[row["probe"][metric] for row in run["trace"]] for run in runs]
        increases = [[b - a for a, b in zip(values, values[1:])] for values in series]
        probe_summary[metric] = {
            "initial_mean": mean(values[0] for values in series),
            "final_mean": mean(values[-1] for values in series),
            "final_by_seed": {str(run["seed"]): values[-1] for run, values in zip(runs, series, strict=True)},
            "worst_increase": max(0.0, max(map(max, increases))),
            "cliffs": sum(delta >= CLIFF_DELTA for row in increases for delta in row),
        }
    rollouts = [row for run in runs for row in run["trace"][1:]]
    seconds = sum(run["seconds"] for run in runs)
    positions = sum(row["positions"] for row in rollouts)
    return {
        "critic_parameters": runs[0]["critic_parameters"],
        "training_seconds": seconds,
        "positions": positions,
        "positions_per_second": positions / seconds,
        "rollout_outcomes": sum_counts([row["outcomes"] for row in rollouts]),
        "standard_rollout_outcomes": sum_counts([row["standard_outcomes"] for row in rollouts]),
        "probe": probe_summary,
        "mate_in_one_mass": {
            key: mean(run["mate_in_one_mass"][key] for run in runs)
            for key in ("initial", "final")
        },
        "uniform_eval": {
            key: sum_counts([run["uniform_eval"][key] for run in runs])
            for key in runs[0]["uniform_eval"]
        },
    }


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    single = commands.add_parser("train", help="train one critic layout")
    single.add_argument("--layout", choices=LAYOUTS, default="shared")
    single.add_argument("--seed", type=int, default=11)
    compare = commands.add_parser("compare", help="train shared, then independent, on paired seeds")
    compare.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    defaults = Settings()
    for command in (single, compare):
        command.add_argument("--out", type=Path, default=DEFAULT_OUT)
        command.add_argument("--updates", type=int, default=defaults.updates)
        command.add_argument("--games-per-update", type=int, default=defaults.games_per_update)
        command.add_argument("--max-plies", type=int, default=defaults.max_plies)
        command.add_argument("--minibatch-size", type=int, default=defaults.minibatch_size)
        command.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    assessment = commands.add_parser("eval", help="evaluate an actor on held-out positions")
    assessment.add_argument("checkpoint", type=Path)
    assessment.add_argument("--opponent", type=Path, help="opponent checkpoint; default: uniform legal")
    assessment.add_argument("--seed", type=int, default=11)
    return root


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "eval":
        actor, _, settings = load_checkpoint(args.checkpoint)
        opponent = load_checkpoint(args.opponent)[0] if args.opponent is not None else None
        print(evaluate(actor, opponent, start_pools()[2], settings.max_plies, args.seed))
        return
    try:
        settings = Settings(
            args.updates, args.games_per_update, args.max_plies, args.minibatch_size, args.learning_rate,
        )
    except ValueError as error:
        cli.error(str(error))
    if args.command == "compare" and len(args.seeds) != len(set(args.seeds)):
        cli.error("comparison seeds must be distinct")
    pools = start_pools()
    probe, probe_metadata = build_probe(pools[1], settings.max_plies)
    print(f"Fixed probe: {probe_metadata}", flush=True)
    write_json(args.out / "probe.json", probe_metadata)
    if args.command == "train":
        run_one(args.layout, args.seed, settings, args.out, pools, probe)
        return
    summaries = {
        layout: summarize([run_one(layout, seed, settings, args.out, pools, probe) for seed in args.seeds])
        for layout in LAYOUTS
    }
    head_to_head = []
    for seed in args.seeds:
        independent, shared = [
            load_checkpoint(args.out / layout / f"seed-{seed}" / "checkpoint.pt")[0]
            for layout in ("independent", "shared")
        ]
        head_to_head.append(evaluate(independent, shared, pools[2], settings.max_plies, seed))
    report = {
        "seeds": args.seeds,
        "settings": asdict(settings),
        "cliff_delta": CLIFF_DELTA,
        "fixed_probe": probe_metadata,
        "layouts": summaries,
        "independent_vs_shared": {
            key: sum_counts([row[key] for row in head_to_head]) for key in head_to_head[0]
        },
        "head_to_head_by_seed": dict(zip(map(str, args.seeds), head_to_head, strict=True)),
    }
    path = args.out / "comparison.json"
    write_json(path, report)
    print(f"Independent vs shared: {report['independent_vs_shared']}", flush=True)
    print(f"Comparison written to {path}", flush=True)


if __name__ == "__main__":
    main()
