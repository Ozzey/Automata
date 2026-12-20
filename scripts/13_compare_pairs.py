#!/usr/bin/env python3
"""All metrics for arbitrary automaton pairs (cross-task, cross-algorithm, cross-simulator studies).

pairs CSV columns: reference_id, query_id (execution ids). Labels of the two
executions may differ; the metric uses the task specification of the reference.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.distances import METRIC_KEYS, AutomataDistance
from automata_metrics.serialization import load_automaton


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--automata", type=Path, default=Path("results/automata"))
    p.add_argument("--pairs", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("results/pairs.csv"))
    args = p.parse_args()
    metric = AutomataDistance(load_config(args.config))
    rows = []
    for _, pair in pd.read_csv(args.pairs).iterrows():
        a = load_automaton(args.automata / f"{pair['reference_id']}.automaton.json")
        b = load_automaton(args.automata / f"{pair['query_id']}.automaton.json")
        result = metric.compare(a, b)
        rows.append({"reference_id": pair["reference_id"], "query_id": pair["query_id"],
                     **{f"S_{k}": result.metric_scores[k] for k in METRIC_KEYS}})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.6f")
    print(f"compared {len(rows)} pairs -> {args.out}")


if __name__ == "__main__":
    main()
