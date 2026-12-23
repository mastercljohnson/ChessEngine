"""A shared actor architecture and two matched-capacity critic layouts."""

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .env import ACTION_SIZE, OBS_SIZE

LAYOUTS = ("shared", "independent")
PADDING = -1
ACTOR_WIDTHS = (128, 64)


def mlp(width: int, output: int, second_width: int = 64) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(OBS_SIZE, width),
        nn.ReLU(),
        nn.Linear(width, second_width),
        nn.ReLU(),
        nn.Linear(second_width, output),
    )


class Actor(nn.Module):
    def __init__(self, widths: tuple[int, int] = ACTOR_WIDTHS) -> None:
        super().__init__()
        first, second = widths
        if min(first, second) < 1:
            raise ValueError("actor widths must be positive")
        self.widths = widths
        self.net = mlp(first, ACTION_SIZE, second)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)


class SplitCritics(nn.Module):
    """Return two logits ordered as win, loss, from the mover's perspective."""

    def __init__(self, layout: str) -> None:
        super().__init__()
        if layout == "shared":
            # The two rows of the final Linear layer are independent scalar heads.
            self.shared = mlp(128, 2)
        elif layout == "independent":
            self.win = mlp(64, 1)
            self.loss = mlp(64, 1)
        else:
            raise ValueError(f"unknown critic layout: {layout}")
        self.layout = layout
        # Match initial predictions across layouts independently of fan-in.
        heads = (self.shared[-1],) if layout == "shared" else (self.win[-1], self.loss[-1])
        for head in heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        if self.layout == "shared":
            return self.shared(states)
        return torch.cat((self.win(states), self.loss(states)), dim=-1)


def pad_actions(actions: Sequence[tuple[int, ...]]) -> torch.Tensor:
    return pad_sequence(
        [torch.tensor(row, dtype=torch.long) for row in actions],
        batch_first=True,
        padding_value=PADDING,
    )


def masked_policy(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Return log probabilities in legal-slot order, with impossible padding.

    ``actions`` contains only board-legal action IDs, followed by padding.
    Rows must be nonterminal and have at least one legal action.
    """
    legal_logits = logits.gather(1, actions.clamp_min(0))
    return legal_logits.masked_fill(actions == PADDING, -torch.inf).log_softmax(dim=1)


def train_losses(
    actor: Actor,
    critics: SplitCritics,
    states: torch.Tensor,
    actions: torch.Tensor,
    selected: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = critics(states)
    with torch.no_grad():
        probabilities = scores.sigmoid()
        baseline = probabilities[:, 0] - probabilities[:, 1]
        advantage = targets[:, 0] - targets[:, 1] - baseline
    log_probs = masked_policy(actor(states), actions)
    chosen = log_probs.gather(1, selected[:, None]).squeeze(1)
    return -(chosen * advantage).mean(), F.binary_cross_entropy_with_logits(scores, targets)
