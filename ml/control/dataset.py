"""The JSONL dataset: a metadata header line, then one position and continuation per line."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from ..core.files import atomic_output


DATA_FORMAT = "chess-control-lines-v1"


@dataclass(frozen=True)
class ControlLine:
    game: str
    fen: str
    pv: tuple[str, ...]


def read_dataset(path: Path) -> tuple[dict, list[ControlLine]]:
    with path.open(encoding="utf-8") as file:
        metadata = json.loads(file.readline())
        if (
            not isinstance(metadata, dict) or metadata.get("format") != DATA_FORMAT
            or type(metadata.get("horizon")) is not int or metadata["horizon"] < 1
        ):
            raise ValueError(f"{path}: invalid control dataset header")
        lines = []
        for number, line in enumerate(file, 2):
            try:
                record = json.loads(line)
                if not isinstance(record["pv"], list) or not all(isinstance(m, str) for m in record["pv"]):
                    raise ValueError("expected a list of UCI moves")
                if not all(isinstance(record[key], str) and record[key] for key in ("game", "fen")):
                    raise ValueError("expected a game ID and FEN")
                lines.append(ControlLine(record["game"], record["fen"], tuple(record["pv"])))
            except (TypeError, KeyError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    return metadata, lines


def write_dataset(path: Path, metadata: dict, lines: Iterable[ControlLine]) -> None:
    with atomic_output(path) as temporary:
        with temporary.open("w", encoding="utf-8") as file:
            file.write(json.dumps(metadata) + "\n")
            for line in lines:
                file.write(json.dumps(asdict(line)) + "\n")
