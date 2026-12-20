#!/usr/bin/env python3
"""Per-case score plots, score spreads and threshold curves from results/."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.reporting import per_case_plots, spread_plots, threshold_plots


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--scores", type=Path, default=Path("results/scores.csv"))
    p.add_argument("--tables", type=Path, default=Path("results/tables"))
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    args = p.parse_args()
    scores = pd.read_csv(args.scores, dtype={"scenario": str})
    table = pd.read_csv(args.tables / "classification.csv")
    tau = load_config(args.config).get("evaluation", {}).get("tau", {})
    written = per_case_plots(scores, args.out, tau) + spread_plots(scores, args.out, tau) + threshold_plots(table, args.out, tau)
    print(f"wrote {len(written)} figures to {args.out}")


if __name__ == "__main__":
    main()
