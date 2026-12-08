"""Where a case is read from and its result written to: JSON files on this machine."""

import json
from pathlib import Path


def read_json(path: str) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: str, data: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
