#!/usr/bin/env python3
"""Example figure: the end-effector path of a failed execution against its
reference, and the execution's similarity scores (paper Fig. failure example).

The execution is the failure of the given task and scenario with the highest
structural similarity and, among those, the lowest physical-feature similarity:
it follows the reference's phases but differs in what happens inside them.
Writes <out>/failure_example_<task>.{png,pdf} and prints the execution chosen.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.dataset import Dataset
from automata_metrics.reporting import METRIC_COLORS, PALETTE, SCORE_LIMITS, STYLE, TEXTWIDTH, save_figure


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--platform", default="real")
    p.add_argument("--task", default="open_left_cabinet")
    p.add_argument("--scenario", default="s03")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    out = args.out or (args.results / "comparisons"); out.mkdir(parents=True, exist_ok=True)
    group = "real" if args.platform == "real" else "sim"
    scores = pd.read_csv(args.results / group / "scores.csv", dtype={"scenario": str})
    s = scores[(scores.platform == args.platform) & (scores.task == args.task) & (scores.scenario == args.scenario) & (scores.outcome == "failure")]
    chosen = s.sort_values(["S_M6", "S_M4"], ascending=[False, True]).iloc[0]
    data = Dataset(args.dataset)
    ref = next(e for e in data.executions(platform=args.platform, task=args.task, scenario=args.scenario) if e.is_reference)
    ex = data.executions(execution_id=chosen.execution_id)[0]
    r, q = ref.read(), ex.read()
    tau = load_config(args.config).get("evaluation", {}).get("tau", {})
    metrics = [m for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"] if f"S_{m}" in chosen.index and not pd.isna(chosen[f"S_{m}"])]
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6), gridspec_kw={"width_ratios": [1.15, 1]}, constrained_layout=True)
        for frame, color, label in ((r, PALETTE["blueA"], "reference"), (q, PALETTE["orA"], "failed execution")):
            ax1.plot(frame.pos_x, frame.pos_z, color=color, lw=1.2, label=label)
            ax1.plot(frame.pos_x.iloc[0], frame.pos_z.iloc[0], "o", color=color, ms=4)
            ax1.plot(frame.pos_x.iloc[-1], frame.pos_z.iloc[-1], "s", color=color, ms=4)
        ax1.set_xlabel("$x$ (m)"); ax1.set_ylabel("$z$ (m)"); ax1.set_title("end-effector path (start: circle, end: square)")
        ax1.grid(alpha=0.5); ax1.legend(frameon=False); ax1.set_aspect("equal", adjustable="datalim")
        x = np.arange(len(metrics))
        ax2.bar(x, [chosen[f"S_{m}"] for m in metrics], 0.7, color=[METRIC_COLORS[m] for m in metrics])
        ax2.hlines([tau.get(m, np.nan) for m in metrics], x - 0.42, x + 0.42, color=PALETTE["ink"], lw=0.9, ls=(0, (3, 2)),
                   label=r"fixed threshold $\tau_k$")
        ax2.set_xticks(x); ax2.set_xticklabels([f"$M_{m[1]}$" for m in metrics])
        ax2.set_ylim(*SCORE_LIMITS); ax2.set_ylabel("similarity $S_k$"); ax2.grid(axis="y", alpha=0.5)
        ax2.set_title(f"scores of the failed execution ({chosen.execution_id.split('__')[-1]})")
        ax2.legend(frameon=False, loc="upper right")
        save_figure(fig, out / f"failure_example_{args.task}")
    print("chosen:", chosen.execution_id, {m: round(float(chosen[f"S_{m}"]), 3) for m in metrics}, "phases:", chosen.phases, "| reference:", chosen.reference_phases)


if __name__ == "__main__":
    main()
