#!/usr/bin/env python3
"""Compare every execution with its scenario's reference: d_k and S_k = exp(-d_k), k = 1..8.

M8 (learned weights) is fit by cross-validation over scenarios, so no execution
is scored with weights fit on its own label.
"""
from __future__ import annotations

from pathlib import Path

from _common import add_filters, filters, parser

from automata_metrics.config import load_config
from automata_metrics.dataset import Dataset
from automata_metrics.evaluation import add_learned_metric, score_executions, write_json


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--automata", type=Path, default=Path("results/automata"))
    p.add_argument("--out", type=Path, default=Path("results/scores.csv"))
    p.add_argument("--beta", type=float, default=1.0e-3, help="M8 regularization")
    p.add_argument("--no-m8", action="store_true", help="Skip the learned-weight metric")
    add_filters(p)
    args = p.parse_args()
    scores = score_executions(Dataset(args.dataset), args.automata, load_config(args.config), **filters(args))
    if not args.no_m8:
        scores, fits = add_learned_metric(scores, beta=args.beta)
        write_json(fits, args.out.with_name("m8_weights.json"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out, index=False, float_format="%.6f")
    print(f"scored {len(scores)} executions -> {args.out}")


if __name__ == "__main__":
    main()
