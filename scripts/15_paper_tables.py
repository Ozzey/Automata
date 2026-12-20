#!/usr/bin/env python3
"""LaTeX tables for the paper: the metric table and the task table.

  <out>/metric_table.tex   M1-M8: what each compares, its inputs, when it is not
                           applicable, and its fixed decision threshold (configs/default.yaml)
  <out>/task_table_{a,b}.tex every task: platform, robot, controller, tracked frame, recorded
                           signal groups, phases of the first reference, scenarios, N
  <out>/controller_table.tex
                           controller pairs (comparisons/controllers.csv from 14_comparisons.py):
                           similarity between the references and cross-controller verification accuracy
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.dataset import GROUPS, Dataset
from automata_metrics.reporting import task_name
from automata_metrics.serialization import load_automaton

PLATFORM = {"real": "Real", "isaac_sim": "Isaac Sim", "isaac_lab": "Isaac Lab", "mujoco": "MuJoCo",
            "gym_pybullet_drones": "Gym-PyBullet-Drones", "pyflyt": "PyFlyt", "unity": "Unity"}  # the paper's names
METRICS = [  # (key, name, compares, inputs, not applicable when)
    ("M1", "State correspondence", "order-preserving alignment of the phase sequences", "phase labels", "--"),
    ("M2", "Symbolic label", "active phase labels over the normalized task time", "phase labels, durations", "--"),
    ("M3", "Timing", "clock bands of matched phases, weighted by timing relevance", "phase durations, $\\rho$, $\\delta_{\\min}$, $\\omega^t$", "reference has no timed phase"),
    ("M4", "Physical feature", "phase features $\\Phi(s)$ against fixed tolerances; unmatched phases count 1", "speed, force, moment, displacement, exit pose, tilt, $\\kappa^{\\phi}$", "--"),
    ("M5", "Transition and guard", "event types and measured signatures $\\psi(e)$ of matched transitions", "event labels, $\\psi(e)$, $\\kappa^{G}$", "no transition in either automaton"),
    ("M6", "Structural", "edit distance of the phase sequences", "phase labels", "--"),
    ("M7", "Composite", "$\\lambda$-weighted $D_S$, $d_5$, $d_6$, $d_U$ over the applicable terms", "all of the above, fixed $\\alpha$, $\\lambda$", "--"),
    ("M8", "Composite, learned weights", "as $M_7$ with $\\lambda$ fit by cross-validation", "all of the above, labeled executions", "--"),
]


def tex(s: str) -> str:
    return s.replace("_", "\\_").replace("&", "\\&")


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    config = load_config(args.config)
    tau = config.get("evaluation", {}).get("tau", {})
    out = args.out or (args.results / "tables"); out.mkdir(parents=True, exist_ok=True)

    lines = ["\\begin{tabular}{llp{5.2cm}p{4.2cm}p{2.6cm}c}", "\\toprule",
             "\\textbf{Metric} & \\textbf{Name} & \\textbf{Compares} & \\textbf{Inputs} & \\textbf{Not applicable when} & $\\boldsymbol{\\tau}$ \\\\", "\\midrule"]
    for key, name, compares, inputs, na in METRICS:
        lines.append(f"$M_{key[1]}$ & {name} & {compares} & {inputs} & {na} & {tau.get(key, '--'):.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "metric_table.tex").write_text("\n".join(lines) + "\n")

    data = Dataset(args.dataset)
    md = data.metadata
    rows = []
    for (platform, task), frame in md.groupby(["platform", "task"], sort=False):
        ref = frame[frame["is_reference"]].sort_values("scenario").iloc[0]
        ex = data.executions(execution_id=ref["execution_id"])[0]
        folder = args.results / ("real" if platform == "real" else "sim") / "automata"
        phases = " $\\to$ ".join(tex(l.replace("_", " ")) for l in load_automaton(folder / f"{ex.execution_id}.automaton.json").nominal_labels())
        cols = set(ex.read().columns)
        groups = [g for g, cs in GROUPS.items() if all(c in cols for c in cs)]
        if any(c.startswith("joint_pos_") for c in cols): groups.append("joints")
        if any(c.startswith("hand_joint_pos_") for c in cols): groups.append("hand")
        if any(c.startswith("tactile_") for c in cols): groups.append("tactile")
        rows.append({"platform": PLATFORM[platform], "task": task_name(task), "robot": ref["robot"].replace("_", " ").replace("+", " + "),
                     "controller": ref["controller"].replace("_", " "), "frame": ref["frame"], "signals": ", ".join(groups),
                     "phases": phases, "scenarios": frame["scenario"].nunique(),
                     "success": int((frame["outcome"] == "success").sum() - frame["is_reference"].sum()),
                     "failure": int((frame["outcome"] == "failure").sum())})
    table = pd.DataFrame(rows)
    table["order"] = table["platform"].map({PLATFORM[k]: i for i, k in enumerate(PLATFORM)})
    table = table.sort_values(["order", "task"], kind="stable").drop(columns="order")
    head = ["\\begin{tabular}{>{\\raggedright\\arraybackslash}p{1.3cm}>{\\raggedright\\arraybackslash}p{2.2cm}"
            ">{\\raggedright\\arraybackslash}p{2.0cm}>{\\raggedright\\arraybackslash}p{2.4cm}c"
            ">{\\raggedright\\arraybackslash}p{1.9cm}>{\\raggedright\\arraybackslash}p{4.3cm}rrr}", "\\toprule",
            "\\textbf{Platform} & \\textbf{Task} & \\textbf{Robot} & \\textbf{Controller} & \\textbf{Frame} & \\textbf{Signals}"
            " & \\textbf{Phases of the reference} & \\textbf{Sc.} & \\textbf{Succ.} & \\textbf{Fail.} \\\\"]
    # two parts so that each fits on a page: real robot and classical simulators, then learned policies and the rest
    parts = {"task_table_a.tex": ["Real", "Isaac Sim", "MuJoCo"], "task_table_b.tex": ["Isaac Lab", "Gym-PyBullet-Drones", "PyFlyt", "Unity"]}
    for name, platforms in parts.items():
        lines = list(head)
        for platform in platforms:
            lines.append("\\midrule")
            for i, (_, r) in enumerate(table[table["platform"] == platform].iterrows()):
                lines.append(f"{r.platform if i == 0 else ''} & {tex(r.task)} & {tex(r.robot)} & {tex(r.controller)} & {r.frame} & {tex(r.signals)}"
                             f" & {r.phases} & {r.scenarios} & {r.success} & {r.failure} \\\\")
        if name == "task_table_b.tex":
            lines += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\textbf{{Total}}: {len(table)} tasks}} & {table.scenarios.sum()}"
                      f" & {table.success.sum()} & {table.failure.sum()} \\\\"]
        lines += ["\\bottomrule", "\\end{tabular}"]
        (out / name).write_text("\n".join(lines) + "\n")

    ctab = pd.read_csv(args.results / "comparisons" / "controllers.csv")
    lines = ["\\begin{tabular}{lccccccc}", "\\toprule",
             " & \\multicolumn{4}{c}{\\textbf{Similarity of the references}} & \\multicolumn{3}{c}{\\textbf{Verification accuracy, executions of B}} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}",
             "\\textbf{Controllers A vs B} & $M_6$ & $M_3$ & $M_4$ & $M_7$ & $M_6$, ref.\\ A & $M_7$, ref.\\ A & $M_7$, ref.\\ B \\\\", "\\midrule"]
    for pair, g in ctab.groupby("pair", sort=False):
        m = g.mean(numeric_only=True)
        lines.append(f"{tex(pair)} & {m.S_M6_references:.2f} & {m.S_M3_references:.2f} & {m.S_M4_references:.2f} & {m.S_M7_references:.2f}"
                     f" & {m.acc_M6_cross_reference:.2f} & {m.acc_M7_cross_reference:.2f} & {m.acc_M7_own_reference:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "controller_table.tex").write_text("\n".join(lines) + "\n")
    table.to_csv(out / "task_table.csv", index=False)
    print(f"wrote metric_table.tex, task_table_a/b.tex ({len(table)} tasks), controller_table.tex to {out}")


if __name__ == "__main__":
    main()
