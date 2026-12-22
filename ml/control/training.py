"""Train the square-control model and save a checkpoint."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..core.files import atomic_output
from ..core.splits import split_by_game
from .dataset import read_dataset
from .model import CHECKPOINT_FORMAT, new_model
from .targets import tensor_dataset


def control_loss(
    logits: torch.Tensor, targets: torch.Tensor, complete: torch.Tensor, *, future_weight: float,
) -> torch.Tensor:
    """Attack BCE, plus future-grid MSE on positions with a full continuation."""
    attack_loss = F.binary_cross_entropy_with_logits(logits[:, :2], targets[:, :2])
    if future_weight == 0 or not complete.any():
        return attack_loss
    future_loss = F.mse_loss(logits[complete, 2], targets[complete, 2])
    return attack_loss + future_weight * future_loss


def fit(
    model: nn.Module, batches: DataLoader, *, attack_epochs: int, joint_epochs: int,
    learning_rate: float, future_weight: float,
) -> None:
    """Train the attack grids alone for `attack_epochs`, then all three for `joint_epochs`."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    epochs = attack_epochs + joint_epochs
    for epoch in range(1, epochs + 1):
        attack_only = epoch <= attack_epochs
        total_loss = 0.0
        for inputs, targets, complete in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = control_loss(
                model(inputs), targets, complete, future_weight=0.0 if attack_only else future_weight,
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(inputs)
        print(
            f"Epoch {epoch}/{epochs} ({'attacks only' if attack_only else 'all three grids'}): "
            f"train loss {total_loss / len(batches.dataset):.4f}",
            flush=True,
        )


@torch.inference_mode()
def evaluate(model: nn.Module, batches: DataLoader, *, future_trained: bool) -> dict:
    """Attack F1 per color, and future-grid MSE against a no-change baseline."""
    model.eval()
    true_positive, false_positive, false_negative = (torch.zeros(2, dtype=torch.long) for _ in range(3))
    future_error = baseline_error = 0.0
    future_count = squares = 0
    for inputs, targets, complete in batches:
        logits = model(inputs)
        actual = targets[:, :2].bool()
        predicted = logits[:, :2] >= 0  # sigmoid(logit) >= 0.5
        true_positive += (predicted & actual).sum(dim=(0, 2, 3))
        false_positive += (predicted & ~actual).sum(dim=(0, 2, 3))
        false_negative += (~predicted & actual).sum(dim=(0, 2, 3))
        if future_trained and complete.any():
            net_now = targets[complete, 0] - targets[complete, 1]
            future_target = targets[complete, 2]
            baseline_error += F.mse_loss(net_now, future_target, reduction="sum").item()
            future_error += F.mse_loss(logits[complete, 2], future_target, reduction="sum").item()
            future_count += len(future_target)
            squares += future_target.numel()
    denom = (2 * true_positive + false_positive + false_negative).clamp(min=1)
    white_f1, black_f1 = (2 * true_positive / denom).tolist()
    return {
        "white_f1": white_f1, "black_f1": black_f1, "future_positions": future_count,
        "future_mse": future_error / squares if squares else None,
        "persistence_mse": baseline_error / squares if squares else None,
    }


def train_model(
    dataset: Path, output: Path, *, attack_epochs: int, joint_epochs: int, batch_size: int,
    learning_rate: float, future_weight: float, heldout_fraction: float, seed: int,
) -> dict:
    """Train on `dataset`, print held-out metrics, save a checkpoint to `output`, and return the metrics."""
    if dataset.resolve() == output.resolve():
        raise ValueError("checkpoint output must not overwrite the label dataset")
    if attack_epochs + joint_epochs == 0:
        raise ValueError("set at least one attack or joint training epoch")
    metadata, lines = read_dataset(dataset)
    train_lines, heldout_lines = split_by_game(
        lines, heldout_fraction=heldout_fraction, seed=seed,
        fixed_heldout_games=metadata.get("heldout_games"),
    )
    horizon = metadata["horizon"]
    train = tensor_dataset(train_lines, horizon)
    heldout = tensor_dataset(heldout_lines, horizon)
    train_complete = int(train.tensors[2].sum())
    heldout_complete = int(heldout.tensors[2].sum())
    if joint_epochs and (not train_complete or not heldout_complete):
        raise ValueError("need full Stockfish lines in both splits; increase --depth or use more games")
    print(
        f"Split by game: {len(train)} train ({train_complete} full lines), "
        f"{len(heldout)} held out ({heldout_complete} full lines)"
        + (" [fixed split]" if metadata.get("heldout_games") else ""),
        flush=True,
    )

    train_batches = DataLoader(
        train, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    heldout_batches = DataLoader(heldout, batch_size=batch_size)
    torch.manual_seed(seed)
    model = new_model()
    fit(
        model, train_batches, attack_epochs=attack_epochs, joint_epochs=joint_epochs,
        learning_rate=learning_rate, future_weight=future_weight,
    )

    future_trained = joint_epochs > 0
    metrics = evaluate(model, heldout_batches, future_trained=future_trained)
    print(f"Held-out attack F1: White {metrics['white_f1']:.3f}, Black {metrics['black_f1']:.3f}")
    if future_trained:
        print(
            f"Held-out future MSE: {metrics['future_mse']:.4f} "
            f"(current-control baseline: {metrics['persistence_mse']:.4f})"
        )

    checkpoint = {
        "format": CHECKPOINT_FORMAT, "weights": model.state_dict(), "teacher": metadata,
        "future_trained": future_trained, "metrics": metrics,
        "training": {
            "seed": seed, "attack_epochs": attack_epochs, "joint_epochs": joint_epochs,
            "future_weight": future_weight, "learning_rate": learning_rate, "batch_size": batch_size,
            "train_positions": len(train), "heldout_positions": len(heldout),
            "train_games": len({line.game for line in train_lines}),
            "heldout_games": len({line.game for line in heldout_lines}),
        },
    }
    with atomic_output(output) as temporary:
        torch.save(checkpoint, temporary)
    return metrics
