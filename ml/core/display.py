"""Text output for board-sized grids."""

from collections.abc import Sequence


def print_grid(label: str, grid: Sequence[Sequence[float]]) -> None:
    """Print a [rank, file] grid (a1 at [0][0]) with rank 8 at the top."""
    print(f"\n{label}")
    print("  " + "".join(f"{file:>7}" for file in "abcdefgh"))
    for rank, row in zip(range(8, 0, -1), reversed(grid)):
        print(f"{rank} " + "".join(f"{value:+7.3f}" for value in row))
