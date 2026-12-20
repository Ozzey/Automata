#!/usr/bin/env python3
"""Classification tables (paper tables, per platform) from scores.csv."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.evaluation import classification_table, fixed_threshold_table, separation, split_overview, task_overview
from automata_metrics.reporting import latex_classification, latex_summary


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--scores", type=Path, default=Path("results/scores.csv"))
    p.add_argument("--out", type=Path, default=Path("results/tables"))
    args = p.parse_args()
    scores = pd.read_csv(args.scores, dtype={"scenario": str})
    config = load_config(args.config)
    taus = config.get("evaluation", {}).get("thresholds", [0.5, 0.6, 0.7, 0.8, 0.9])
    args.out.mkdir(parents=True, exist_ok=True)
    table = classification_table(scores, taus)
    table.to_csv(args.out / "classification.csv", index=False, float_format="%.6f")
    classification_table(scores, taus, by=["platform", "task"]).to_csv(
        args.out / "classification_by_task.csv", index=False, float_format="%.6f")
    separation(scores).to_csv(args.out / "separation.csv", index=False, float_format="%.6f")
    specs = [k for k in config.get("tasks", {}) if k not in ("default", "generic")]
    task_overview(scores, taus, specs).to_csv(args.out / "per_task_overview.csv", index=False, float_format="%.6f")
    dev = str(config.get("evaluation", {}).get("development_scenario", "s01"))
    split_overview(scores, taus, specs, dev).to_csv(args.out / "per_task_overview_by_split.csv", index=False, float_format="%.6f")
    tau = config.get("evaluation", {}).get("tau")
    if tau:
        fixed = fixed_threshold_table(scores, tau, dev)
        fixed.to_csv(args.out / "per_task_fixed_tau.csv", index=False, float_format="%.6f")
        summary = fixed.groupby(["split", "metric"]).agg(tasks=("task", "size"), mean_accuracy=("accuracy", "mean"),
                                                          tasks_ge_0_96=("accuracy", lambda a: int((a >= 0.96).sum())),
                                                          min_accuracy=("accuracy", "min")).reset_index()
        summary.to_csv(args.out / "fixed_tau_summary.csv", index=False, float_format="%.6f")
    for platform in sorted(table["platform"].unique()):
        (args.out / f"classification_{platform}.tex").write_text(latex_classification(table, platform, tau))
    (args.out / "summary.tex").write_text(latex_summary(table))
    applicable = table[table["N"] > 0]  # a metric not applicable on a whole platform has no decisions
    best = applicable.loc[applicable.groupby(["platform", "metric"])["accuracy"].idxmax()]
    print(best[["platform", "metric", "tau", "accuracy", "f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
