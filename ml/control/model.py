"""The square-control model and its checkpoint format."""

import pickle
from pathlib import Path

import torch

from ..core.model import BitboardMLP


OUTPUT_CHANNELS = (
    "White square-control logits",
    "Black square-control logits",
    "Signed future square control",
)
CHECKPOINT_FORMAT = "chess-bitboard-control-v1"


def new_model() -> BitboardMLP:
    """Return an untrained model with one output grid per OUTPUT_CHANNELS entry.

    The first two channels are attack logits, not legal move destinations.
    The third is an unbounded forecast trained against average White-minus-Black
    attacks along a continuation. It does not represent centipawns.
    No channel is meaningful until the model is trained.
    """
    return BitboardMLP(len(OUTPUT_CHANNELS))


def load_checkpoint(path: Path) -> tuple[BitboardMLP, dict]:
    """Return the trained model in eval mode and the checkpoint written by `training`."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{path}: expected a bitboard control checkpoint")
        model = new_model()
        model.load_state_dict(checkpoint["weights"])
    except (EOFError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError(f"{path}: {error}") from error
    return model.eval(), checkpoint
