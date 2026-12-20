"""Shared argument helpers for the numbered scripts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow running without `pip install -e .`
    sys.path.insert(0, str(ROOT))

from automata_metrics.config import DEFAULT_CONFIG_PATH  # noqa: E402


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                   help="Method config; task files are read from its tasks/ folder")
    return p


def add_filters(p: argparse.ArgumentParser) -> None:
    p.add_argument("--platform", default=None, help="Only this platform")
    p.add_argument("--task", default=None, help="Only this task")
    p.add_argument("--scenario", default=None, help="Only this scenario")


def filters(args: argparse.Namespace) -> dict[str, str | None]:
    return {"platform": args.platform, "task": args.task, "scenario": args.scenario}
