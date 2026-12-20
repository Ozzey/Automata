from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .automaton import TimedAutomaton


def save_automaton(automaton: TimedAutomaton, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(automaton.to_dict(), f, indent=2, sort_keys=True)


def load_automaton(path: str | Path) -> TimedAutomaton:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    return TimedAutomaton.from_dict(data)


def load_automata_from_dir(path: str | Path) -> list[TimedAutomaton]:
    root = Path(path)
    files = sorted(root.glob("*.json"))
    return [load_automaton(file) for file in files]
