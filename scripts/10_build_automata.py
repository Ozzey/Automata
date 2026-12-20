#!/usr/bin/env python3
"""Build one timed automaton per execution (paper Sec. IV). Outcome labels are not read."""
from __future__ import annotations

from pathlib import Path

from _common import add_filters, filters, parser

from automata_metrics.config import load_config
from automata_metrics.dataset import Dataset
from automata_metrics.pipeline import build_dataset


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("results/automata"))
    add_filters(p)
    args = p.parse_args()
    written = build_dataset(Dataset(args.dataset), args.out, load_config(args.config), **filters(args))
    print(f"wrote {len(written)} automata to {args.out}")


if __name__ == "__main__":
    main()
