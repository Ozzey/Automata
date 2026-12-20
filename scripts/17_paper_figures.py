#!/usr/bin/env python3
"""Figures and tables of the paper, and the same for every platform group, from the
real and simulated results of run_reproduction.sh.

  <results>/paper/classification.csv           accuracy, precision, recall, F1, confusion counts per group, tau, metric
  <results>/paper/classification_<group>.tex   one table per group; * marks the fixed threshold of each metric
  <results>/paper/thresholds_<measure>.{pdf,png}
                                               accuracy / precision / F1 of every metric at every threshold, one panel per group
  <results>/paper/spread/<group>.{pdf,png}     mean and range of the scores of successes and failures per task
  <results>/paper/per_case/<platform>/<task>.{pdf,png}   (4 x 2 panels, half text width)
                                               scores of every execution of the development scenario against its reference
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.evaluation import classification_table
from automata_metrics.reporting import latex_classification, per_case_plots, spread_plot, task_name, threshold_heatmaps

GROUPS = [  # (key, title, platforms) in the column order of the paper's summary table
    ("real", "Real robot", ["real"]),
    ("isaac_sim", "Isaac Sim", ["isaac_sim"]),
    ("mujoco", "MuJoCo", ["mujoco"]),
    ("isaac_lab", "Isaac Sim RL (Isaac Lab)", ["isaac_lab"]),
    ("drones", "Gym-PyBullet-Drones and PyFlyt", ["gym_pybullet_drones", "pyflyt"]),
    ("unity", "Unity", ["unity"]),
]
SHORT = {"gym_pybullet_drones": "Gym-PyBullet-Drones", "pyflyt": "PyFlyt"}  # the paper's platform names


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--results", required=True, type=Path, help="folder with real/ and sim/ (run_reproduction.sh output)")
    args = p.parse_args()
    config = load_config(args.config)
    evaluation = config.get("evaluation", {})
    tau = evaluation.get("tau", {})
    taus = evaluation.get("thresholds", [0.5, 0.6, 0.7, 0.8, 0.9])
    dev = str(evaluation.get("development_scenario", "s01"))
    out = args.results / "paper"; out.mkdir(parents=True, exist_ok=True)

    scores = pd.concat([pd.read_csv(args.results / part / "scores.csv", dtype={"scenario": str}) for part in ("real", "sim")],
                       ignore_index=True)
    group_of = {platform: key for key, _, platforms in GROUPS for platform in platforms}
    scores["group"] = scores["platform"].map(group_of)

    table = classification_table(scores, taus, by="group").rename(columns={"group": "platform"})
    table.to_csv(out / "classification.csv", index=False, float_format="%.6f")
    for key, _, _ in GROUPS:
        (out / f"classification_{key}.tex").write_text(latex_classification(table, key, tau))
    for measure in ("accuracy", "precision", "f1"):
        threshold_heatmaps(table, out / f"thresholds_{measure}", measure, tau, [(k, t) for k, t, _ in GROUPS])

    for key, _, platforms in GROUPS:
        frame = scores[scores["group"] == key]
        mixed = len(platforms) > 1  # a mixed group names the platform on a second tick line: vertical ticks, taller figure
        label = (lambda platform, task: f"{task_name(task)}\n({SHORT[platform]})") if mixed else None
        spread_plot(frame, out / "spread" / key, tau, label, height=3.6 if mixed else None, tick_rotation=90 if mixed else 40)
    written = per_case_plots(scores[scores["scenario"] == dev], out / "per_case_tmp", tau, [dev], layout="tall")
    for path in written:  # per_case_tmp/per_case/<platform>/<task>/<dev>.pdf -> per_case/<platform>/<task>.pdf
        platform, task = path.parts[-3], path.parts[-2]
        for ext in (".pdf", ".png"):
            target = out / "per_case" / platform / f"{task}{ext}"
            target.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(ext).replace(target)
    for d in sorted((out / "per_case_tmp").rglob("*"), reverse=True):
        d.rmdir()
    (out / "per_case_tmp").rmdir()
    print(f"{len(GROUPS)} groups, {len(written)} per-case figures -> {out}")


if __name__ == "__main__":
    main()
