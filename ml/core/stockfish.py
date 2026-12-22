"""Locate a Stockfish executable."""

import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLED_STOCKFISH = REPO_ROOT / "tools/stockfish/stockfish/stockfish-windows-x86-64-universal.exe"


def stockfish_path(executable: str | None) -> str:
    """Resolve `executable`, else the bundled Windows build, else `stockfish` on PATH."""
    if executable:
        return shutil.which(executable) or str(Path(executable).resolve())
    if BUNDLED_STOCKFISH.is_file():
        return str(BUNDLED_STOCKFISH)
    if executable := shutil.which("stockfish"):
        return executable
    raise ValueError("Stockfish not found; pass its executable path using --stockfish")
