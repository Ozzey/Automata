#!/usr/bin/env python3
"""Example figure: how two automata are compared (paper Sec. V, metrics M1-M7).

The reference automaton of a scenario and the automaton of one failed execution
are drawn as two chains of states (reference on top). The M1 correspondence is
drawn between matched states; a state without counterpart is outlined in the
failure colour. Every state shows its label and admissible clock interval,
every matched pair the timing distance of M3 (with its relevance weight) and
the physical-feature distance of M4, every transition its event type and,
when paired, the transition-pair distance of M5. The right panel lists the
distances d_k and similarities S_k = exp(-d_k) of the pair for M1-M7 and, so
that it lists the same eight metrics as the failure-example figure, the
similarity S_8 of the learned composite M8 read from <results>/<group>/scores.csv
(M8 is fit by cross-validation in the evaluation, not computed by the library
for one pair, so only its S_8 and fixed threshold are shown, without a d_k).

The execution is chosen as in 16_failure_example.py: the failure of the given
task and scenario with the highest structural similarity and, among those, the
lowest physical-feature similarity. Everything drawn is computed with the
library (AutomatonFactory, AutomataDistance); the d_k agree with scores.csv.
Writes <out>/comparison_example_<task>.{png,pdf} and prints the quantities.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.dataset import Dataset
from automata_metrics.distances import METRIC_KEYS, AutomataDistance
from automata_metrics.pipeline import AutomatonFactory
from automata_metrics.reporting import LIGHT_METRICS, METRIC_COLORS, PALETTE, SCORE_LIMITS, STYLE, TEXTWIDTH, save_figure, task_name
from automata_metrics.task_spec import phase_value, resolve_task_spec

SHORT_NAMES = {"M1": "correspondence", "M2": "label", "M3": "timing", "M4": "feature", "M5": "transition",
               "M6": "structure", "M7": "composite", "M8": "learned"}


def choose_execution(scores: pd.DataFrame, platform: str, task: str, scenario: str) -> pd.Series:
    """Same choice as 16_failure_example.py: highest S_M6, then lowest S_M4, among the failures."""
    s = scores[(scores.platform == platform) & (scores.task == task) & (scores.scenario == scenario) & (scores.outcome == "failure")]
    return s.sort_values(["S_M6", "S_M4"], ascending=[False, True]).iloc[0]


def interval_text(state) -> str:
    lo, hi = state.duration.interval()
    return f"$c\\in[{lo:.1f},\\,{hi:.1f}]$ s"


def trial_of(execution_id: str) -> str:
    return execution_id.split("__")[-1].lstrip("t").lstrip("0") or "0"


def rounded_box(ax, x, y, w, h, face, edge, lw=0.7, ls="-", zorder=3):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=face, edgecolor=edge, linewidth=lw, linestyle=ls, zorder=zorder))


def draw_chains(ax, ref, exe, metric, result, spec, ref_title, exe_title):
    """Two chains of state boxes in inch coordinates (the axes is 1 data unit = 1 in)."""
    ops = result.alignment
    cols = len(ops)
    x0, pitch, bw, bh = 1.06, 0.90, 0.74, 0.40
    y_ref, y_exe = 2.22, 0.86
    xs = [x0 + k * pitch for k in range(cols)]
    pos_ref = {op["left"]: xs[k] for k, op in enumerate(ops) if op["left"] is not None}
    pos_exe = {op["right"]: xs[k] for k, op in enumerate(ops) if op["right"] is not None}
    map_ab = dict(result.matches)
    relevance = (spec.get("timing", {}) or {}).get("relevance", {}) or {"default": 1.0}

    ax.text(0.04, y_ref, ref_title, color=PALETTE["blueA"], ha="left", va="center", fontsize=6.5, fontweight="bold", linespacing=1.15)
    ax.text(0.04, y_exe, exe_title, color=PALETTE["orA"], ha="left", va="center", fontsize=6.5, fontweight="bold", linespacing=1.15)

    # states
    for automaton, pos, y, face, edge in ((ref, pos_ref, y_ref, PALETTE["blueC"], PALETTE["blueA"]),
                                          (exe, pos_exe, y_exe, PALETTE["beige"], PALETTE["orA"])):
        for sid, x in pos.items():
            st = automaton.states[sid]
            matched = (sid in map_ab) if automaton is ref else (sid in {b for _, b in result.matches})
            rounded_box(ax, x, y, bw, bh, face, edge if matched else PALETTE["orA"], lw=0.7 if matched else 1.3)
            ax.text(x, y + 0.085, st.label.replace("_", " "), ha="center", va="center", fontsize=7, fontweight="bold", color=PALETTE["ink"], zorder=4)
            ax.text(x, y - 0.095, interval_text(st), ha="center", va="center", fontsize=6, color=PALETTE["ink"], zorder=4)
    # ghost boxes where a state has no counterpart
    for k, op in enumerate(ops):
        if op["op"] == "delete":
            rounded_box(ax, xs[k], y_exe, bw, bh, "none", PALETTE["orA"], lw=0.8, ls=(0, (2.5, 1.5)))
            ax.text(xs[k], y_exe, "no counterpart\n(unit cost)", ha="center", va="center", fontsize=6, color=PALETTE["orA"], linespacing=1.1)
        elif op["op"] == "insert":
            rounded_box(ax, xs[k], y_ref, bw, bh, "none", PALETTE["orA"], lw=0.8, ls=(0, (2.5, 1.5)))
            ax.text(xs[k], y_ref, "no counterpart\n(unit cost)", ha="center", va="center", fontsize=6, color=PALETTE["orA"], linespacing=1.1)

    # correspondence lines with the per-pair terms of M3 and M4
    y_top, y_bot = y_ref - bh / 2, y_exe + bh / 2
    for a, b in result.matches:
        x = pos_ref[a]
        sa, sb = ref.states[a], exe.states[b]
        ax.plot([x, x], [y_bot, y_top], color=PALETTE["purA"], lw=0.9, zorder=2)
        w = phase_value(relevance, sa.label)
        d_time = metric.timing_distance(sa.duration.interval(), sb.duration.interval())
        d_feat = metric.feature_distance(sa, sb, spec)
        time_text = f"$d_{{\\mathrm{{time}}}}={d_time:.2f}$" + (f"  ($\\omega^t={w:g}$)" if w != 1.0 else "")
        ax.text(x, (y_top + y_bot) / 2 + 0.085, time_text, ha="center", va="center", fontsize=6, color=PALETTE["ink"],
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"), zorder=5)
        ax.text(x, (y_top + y_bot) / 2 - 0.085, f"$d_{{\\mathrm{{feat}}}}={d_feat:.2f}$", ha="center", va="center", fontsize=6, color=PALETTE["ink"],
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"), zorder=5)
        if op_cost := next((op["cost"] for op in ops if op["left"] == a and op["right"] == b), 0.0):
            ax.text(x + bw / 2 - 0.03, y_top - 0.02, f"$c_{{\\mathrm{{corr}}}}={op_cost:.2f}$", ha="right", va="top", fontsize=6, color=PALETTE["purA"], zorder=5)

    # transitions: arrows between consecutive boxes, event type above (reference) or below (execution)
    def arrows(automaton, pos, y, above):
        for t in automaton.transitions:
            if t.source not in pos or t.target not in pos:
                continue
            xa, xb = pos[t.source] + bw / 2, pos[t.target] - bw / 2
            counterpart = None
            if automaton is ref:
                if t.source in map_ab and t.target in map_ab:
                    counterpart = exe.find_transition(map_ab[t.source], map_ab[t.target])
                unmatched = counterpart is None
            else:  # an execution transition is paired when a reference transition maps onto it through M*
                unmatched = not any(map_ab.get(ta.source) == t.source and map_ab.get(ta.target) == t.target for ta in ref.transitions)
            color = PALETTE["orA"] if unmatched else PALETTE["arr"]
            ax.annotate("", xy=(xb, y), xytext=(xa, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=2)
            xm = (xa + xb) / 2
            dy = bh / 2 + 0.07
            label = t.event.replace("_", " ") + (" (unmatched)" if unmatched else "")
            ax.text(xm, y + dy if above else y - dy, label, ha="center", va="bottom" if above else "top", fontsize=6,
                    color=color, fontstyle="italic", zorder=5)
            if automaton is ref and counterpart is not None:
                d_tr = metric.transition_pair_distance(t, counterpart, spec)
                ax.text(xm, y_exe - bh / 2 - 0.21, f"$d_{{\\mathrm{{trans}}}}={d_tr:.2f}$", ha="center", va="top", fontsize=6, color=PALETTE["arr"], zorder=5)
    arrows(ref, pos_ref, y_ref, above=True)
    arrows(exe, pos_exe, y_exe, above=False)

    # legend
    handles = [plt.Line2D([], [], color=PALETTE["purA"], lw=0.9, label=r"state correspondence $\mathcal{M}^{\star}_{ij}$ ($M_1$)"),
               plt.Line2D([], [], color=PALETTE["arr"], lw=0.8, label="paired transition, event type"),
               plt.Line2D([], [], color=PALETTE["orA"], lw=1.2, ls=(0, (2.5, 1.5)), label="state or transition without counterpart")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.01), ncol=3, frameon=False, handlelength=1.6, columnspacing=1.2)
    return xs[-1] + bw / 2


def draw_scores(ax, result, tau, s_m8: float | None = None):
    """Bars of S_k with d_k printed on them; M8 (``s_m8`` from scores.csv) has no d_k and shows its S_8 only."""
    metrics = [m for m in METRIC_KEYS if not math.isnan(result.metric_distances[m])]
    distances = {m: result.metric_distances[m] for m in metrics}
    scores = {m: result.metric_scores[m] for m in metrics}
    if s_m8 is not None and not math.isnan(s_m8):
        metrics.append("M8"); scores["M8"] = s_m8
    y = np.arange(len(metrics))[::-1]
    s = [scores[m] for m in metrics]
    ax.barh(y, s, 0.68, color=[METRIC_COLORS[m] for m in metrics], zorder=2)
    for yi, m, sk in zip(y, metrics, s):
        t = tau.get(m)
        if t is not None:
            ax.plot([t, t], [yi - 0.42, yi + 0.42], color=PALETTE["ink"], lw=0.9, ls=(0, (3, 2)), zorder=3)
        ax.text(SCORE_LIMITS[0] + 0.015, yi, f"{distances[m]:.2f}" if m in distances else "--", ha="left", va="center", fontsize=6,
                color=PALETTE["ink"] if m in LIGHT_METRICS else "white", zorder=4)
        ax.text(1.0 + 0.045, yi, f"{sk:.2f}", ha="left", va="center", fontsize=6, color=PALETTE["ink"], clip_on=False, zorder=4)
    ax.text(SCORE_LIMITS[0] + 0.015, len(metrics) - 0.42, "$d_k$", ha="left", va="bottom", fontsize=6, color=PALETTE["ink"])
    ax.text(1.0 + 0.045, len(metrics) - 0.42, "$S_k$", ha="left", va="bottom", fontsize=6, color=PALETTE["ink"], clip_on=False)
    ax.set_yticks(y)
    ax.set_yticklabels([f"$M_{m[1]}$ {SHORT_NAMES[m]}" for m in metrics])
    ax.set_ylim(-0.6, len(metrics) - 0.2)
    ax.set_xlim(SCORE_LIMITS[0], 1.0)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("similarity $S_k=\\exp(-d_k)$")
    ax.grid(axis="x", alpha=0.5, zorder=0)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("distances and similarities\n(dashes: fixed threshold $\\tau_k$)", fontsize=7)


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
    chosen = choose_execution(scores, args.platform, args.task, args.scenario)
    data = Dataset(args.dataset)
    ref = next(e for e in data.executions(platform=args.platform, task=args.task, scenario=args.scenario) if e.is_reference)
    ex = data.executions(execution_id=chosen.execution_id)[0]
    config = load_config(args.config)
    tau = config.get("evaluation", {}).get("tau", {})
    factory = AutomatonFactory(config)
    a, b = factory.build_execution(ref, ref), factory.build_execution(ex, ref)
    metric = AutomataDistance(config)
    result = metric.compare(a, b)
    spec = resolve_task_spec(config, a.task_type)
    for m in METRIC_KEYS:  # the figure must show the published scores
        if not np.isclose(result.metric_scores[m], chosen[f"S_{m}"], atol=1e-5, equal_nan=True):
            raise AssertionError(f"{m}: recomputed S={result.metric_scores[m]:.4f} differs from scores.csv {chosen[f'S_{m}']:.4f}")

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(TEXTWIDTH, 2.8))
        height = 2.8
        ax1 = fig.add_axes([0.0, 0.0, 5.15 / TEXTWIDTH, 1.0])
        ax1.set_xlim(0, 5.15); ax1.set_ylim(0, height); ax1.set_aspect("equal"); ax1.axis("off")
        ax1.text(0.04, height - 0.07, f"{task_name(args.task)}, scenario {int(args.scenario.lstrip('s')) if args.scenario.lstrip('s').isdigit() else args.scenario}: "
                 "state correspondence of $M_1$ and the per-pair terms of $M_3$ ($d_{\\mathrm{time}}$), $M_4$ ($d_{\\mathrm{feat}}$) and $M_5$ ($d_{\\mathrm{trans}}$)",
                 ha="left", va="top", fontsize=7, color=PALETTE["ink"])
        draw_chains(ax1, a, b, metric, result, spec,
                    f"reference\n$\\mathcal{{A}}_i$, trial {trial_of(ref.execution_id)}",
                    f"failed\nexecution\n$\\mathcal{{A}}_j$, trial {trial_of(ex.execution_id)}")
        ax2 = fig.add_axes([6.05 / TEXTWIDTH, 0.18, 0.78 / TEXTWIDTH, 0.64])
        s_m8 = float(chosen["S_M8"]) if "S_M8" in chosen.index else None  # learned composite: S_8 of scores.csv only
        draw_scores(ax2, result, tau, s_m8)
        save_figure(fig, out / f"comparison_example_{args.task}")

    print("reference:", ref.execution_id, "| execution:", ex.execution_id)
    print("alignment:", [(op["op"], op["left"], op["right"], round(op["cost"], 3)) for op in result.alignment])
    for x, y in result.matches:
        sa, sb = a.states[x], b.states[y]
        print(f"  {x}~{y}: I_a={sa.duration.interval()} I_b={sb.duration.interval()} d_time={metric.timing_distance(sa.duration.interval(), sb.duration.interval()):.3f}"
              f" d_feat={metric.feature_distance(sa, sb, spec):.3f}")
    print("distances:", {m: round(result.metric_distances[m], 3) for m in METRIC_KEYS})
    print("scores:   ", {m: round(result.metric_scores[m], 3) for m in METRIC_KEYS},
          "| S_M8 (scores.csv):", None if s_m8 is None else round(s_m8, 3))


if __name__ == "__main__":
    main()
