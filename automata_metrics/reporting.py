"""Figures and LaTeX tables in the formats used by the paper.

All figures share one style: drawn at their printed size (7.16 in, the IEEE text
width), vector PDF (PNG alongside), the framework-figure palette, successes blue
and failures orange, one colour per metric (METRIC_COLORS, blues, purples and
greys; orange is reserved for failed executions), one display name per task
(task_name), and the fixed decision thresholds tau of the configuration drawn
as dashed ink lines where scores are shown.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluation import ALL_METRICS  # noqa: E402

TABLE_DIGITS = 2  # decimals of the accuracy-type values in the paper's LaTeX tables


def fmt(value: float, digits: int = TABLE_DIGITS) -> str:
    """Round half up (exact fractions such as 23/40 = 0.575 -> 0.58, independent of their
    binary representation) and format with a fixed number of decimals."""
    from decimal import ROUND_HALF_UP, Decimal

    return str(Decimal(repr(round(float(value), 9))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))

# Palette of the framework figure: blues (states), oranges (wrench/features), purples (automaton), ink.
PALETTE = {"blueA": "#2E86DE", "blueB": "#7FB6EC", "blueC": "#CFE3F7", "orA": "#EE9A4D", "orB": "#F6C38F", "beige": "#F2DDBE",
           "purA": "#7B2FE0", "purB": "#B38AEE", "purC": "#D9C6F7", "arr": "#1F4E6E", "grayD": "#8A97A8", "ink": "#1B2A4A"}
SUCCESS, FAILURE = PALETTE["blueA"], PALETTE["orA"]
METRIC_COLORS = {  # the one metric colour key of every figure; no orange (reserved for failed executions)
    "M1": PALETTE["blueA"], "M2": PALETTE["blueB"], "M3": PALETTE["purA"], "M4": PALETTE["purB"], "M5": PALETTE["arr"],
    "M6": PALETTE["grayD"], "M7": PALETTE["ink"], "M8": PALETTE["purC"]}
LIGHT_METRICS = {"M2", "M4", "M6", "M8"}  # light bar colours take ink text on top, the dark ones white
METRIC_NAMES = {"M1": "state correspondence", "M2": "symbolic label", "M3": "timing", "M4": "physical feature",
                "M5": "transition and guard", "M6": "structural", "M7": "composite", "M8": "composite, learned"}
SIMILARITY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(  # light: low, dark: high
    "similarity", ["#FFFFFF", PALETTE["purC"], PALETTE["purB"], PALETTE["purA"], PALETTE["ink"]])
TEXTWIDTH = 7.16  # in
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Helvetica", "Arial", "DejaVu Sans"],
         "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
         "legend.fontsize": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
         "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
         "lines.linewidth": 1.0, "grid.linewidth": 0.4, "pdf.fonttype": 42}
SCORE_LIMITS = (0.3, 1.02)  # S_k = exp(-d_k) >= exp(-1) for every metric
TASK_NAMES = {  # display names where the paper's name differs from the dataset key (keys and file names stay unchanged)
    "open_left_cabinet": "microwave door", "g1_trash_pick": "bag picking", "go2_stiar_climbing": "go2 stair climbing", "go2_stair_climb": "go2 stair climbing"}


def task_name(task: str) -> str:
    """The one display name of a dataset task key, used by every figure and table."""
    return TASK_NAMES.get(task, task.replace("_", " "))


def _metrics(frame: pd.DataFrame) -> list[str]:
    return [m for m in ALL_METRICS if f"S_{m}" in frame.columns and frame[f"S_{m}"].notna().any()]


def save_figure(fig, path: Path) -> list[Path]:
    """<path>.pdf (vector, no creation date, so reruns are byte-identical) and <path>.png (300 dpi)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return [path.with_suffix(".pdf")]


def _metric_title(m: str) -> str:
    return f"$M_{m[1]}$ {METRIC_NAMES[m]}"


def _tau_line(ax, tau: Mapping[str, float] | None, m: str) -> None:
    if tau and m in tau:
        ax.axhline(float(tau[m]), color=PALETTE["grayD"], lw=0.7, ls=(0, (3, 2)), zorder=1)


def per_case_plot(frame: pd.DataFrame, path: Path, tau: Mapping[str, float] | None = None,
                  layout: str = "wide") -> list[Path]:
    """Score of every execution of one scenario against its reference, one panel per metric.

    ``layout``: "wide" is 2 x 4 panels across the text width; "tall" is 4 x 2 panels at half the
    text width, so two tasks fit side by side."""
    metrics = _metrics(frame)
    rows, cols, size = ((4, 2, (TEXTWIDTH / 2 - 0.1, 3.45)) if layout == "tall" else (2, 4, (TEXTWIDTH, 2.9)))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(rows, cols, figsize=size, sharey=True, constrained_layout=True)
        for ax, m in zip(axes.flat, ALL_METRICS):
            ax.set_title(_metric_title(m))
            ax.grid(axis="y", alpha=0.5)
            if m not in metrics:
                ax.text(0.5, 0.5, "not applicable", transform=ax.transAxes, ha="center", va="center", color=PALETTE["grayD"])
                ax.set_xticks([])
                continue
            for outcome, color, style, marker, face in (("success", SUCCESS, "-", "o", SUCCESS), ("failure", FAILURE, "--", "s", "white")):
                part = frame[frame["outcome"] == outcome].sort_values("trial")
                ax.plot(np.arange(1, len(part) + 1), part[f"S_{m}"], ls=style, color=color, marker=marker, ms=2.4,
                        markerfacecolor=face, markeredgewidth=0.6, lw=0.8, label=outcome, zorder=3)
            _tau_line(ax, tau, m)
            n = int(frame["outcome"].value_counts().max())
            ax.set_xlim(0.5, n + 0.5)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
        ax0 = axes.flat[0]
        ax0.set_ylim(*SCORE_LIMITS)
        for ax in axes[:, 0]:
            ax.set_ylabel("similarity $S_k$")
        for ax in axes[-1]:
            ax.set_xlabel("execution")
        handles = [plt.Line2D([], [], color=SUCCESS, marker="o", ms=2.4, lw=0.8, label="successful"),
                   plt.Line2D([], [], color=FAILURE, marker="s", ms=2.4, markerfacecolor="white", ls="--", lw=0.8, label="failed"),
                   plt.Line2D([], [], color=PALETTE["grayD"], lw=0.7, ls=(0, (3, 2)), label=r"fixed threshold $\tau_k$")]
        fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        return save_figure(fig, path)


def per_case_plots(scores: pd.DataFrame, out_dir: Path, tau: Mapping[str, float] | None = None,
                   scenarios: Sequence[str] | None = None, layout: str = "wide") -> list[Path]:
    """One figure per (platform, task, scenario): per_case/<platform>/<task>/<scenario>.pdf."""
    written = []
    for (platform, task, scenario), frame in scores.groupby(["platform", "task", "scenario"], sort=True):
        if scenarios is None or scenario in scenarios:
            written += per_case_plot(frame, out_dir / "per_case" / platform / task / scenario, tau, layout)
    return written


def spread_plot(frame: pd.DataFrame, path: Path, tau: Mapping[str, float] | None = None,
                task_label=None, height: float | None = None, tick_rotation: float = 40) -> list[Path]:
    """Mean and range (min-max) of the scores of successful and failed executions per task, one panel per metric.

    ``task_label(platform, task)`` names the x ticks (default: task_name); ``height`` overrides the figure height
    and ``tick_rotation`` the angle of the tick labels (90: vertical, for long or two-line labels)."""
    metrics = _metrics(frame)
    tasks = list(dict.fromkeys(frame.sort_values(["platform", "task"])[["platform", "task"]].itertuples(index=False, name=None)))
    label = task_label or (lambda platform, task: task_name(task))
    many = len(tasks) > 8  # vertical tick labels keep 2 x 4 panels readable
    rows, cols = 2, 4
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(rows, cols, figsize=(TEXTWIDTH, height or (3.6 if many else 3.2)), sharey=True, sharex=True,
                                 constrained_layout=True)
        x = np.arange(len(tasks))
        keyed = frame.set_index(["platform", "task"])
        for ax, m in zip(axes.flat, ALL_METRICS):
            ax.set_title(_metric_title(m))
            ax.grid(axis="y", alpha=0.5)
            for outcome, color, shift, marker, face in (("success", SUCCESS, -0.14, "o", SUCCESS), ("failure", FAILURE, 0.14, "s", "white")):
                part = keyed[keyed["outcome"] == outcome]
                stats = part.groupby(level=[0, 1])[f"S_{m}"].agg(["mean", "min", "max"]).reindex(tasks) if m in metrics \
                    else pd.DataFrame(np.nan, index=pd.MultiIndex.from_tuples(tasks), columns=["mean", "min", "max"])
                ax.vlines(x + shift, stats["min"], stats["max"], color=color, lw=1.1, zorder=2)
                ax.plot(x + shift, stats["mean"], ls="", marker=marker, ms=3, color=color, markerfacecolor=face,
                        markeredgewidth=0.7, zorder=3)
            _tau_line(ax, tau, m)
            ax.set_xlim(-0.6, len(tasks) - 0.4)
        axes.flat[0].set_ylim(*SCORE_LIMITS)
        for ax in axes[:, 0]:
            ax.set_ylabel("similarity $S_k$")
        for ax in axes[-1]:
            ax.set_xticks(x)
            if tick_rotation == 90 or many:
                ax.set_xticklabels([label(*t) for t in tasks], rotation=90, ha="center", va="top", linespacing=1.1)
            else:
                ax.set_xticklabels([label(*t) for t in tasks], rotation=tick_rotation, ha="right", rotation_mode="anchor")
        handles = [plt.Line2D([], [], color=SUCCESS, marker="o", ms=3, lw=1.1, label="successful: mean and range"),
                   plt.Line2D([], [], color=FAILURE, marker="s", ms=3, markerfacecolor="white", lw=1.1, label="failed: mean and range"),
                   plt.Line2D([], [], color=PALETTE["grayD"], lw=0.7, ls=(0, (3, 2)), label=r"fixed threshold $\tau_k$")]
        fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        return save_figure(fig, path)


def spread_plots(scores: pd.DataFrame, out_dir: Path, tau: Mapping[str, float] | None = None) -> list[Path]:
    written = []
    for platform, frame in scores.groupby("platform", sort=True):
        written += spread_plot(frame, out_dir / "spread" / f"{platform}_spread", tau)
    return written


def threshold_heatmaps(table: pd.DataFrame, path: Path, measure: str = "accuracy", tau: Mapping[str, float] | None = None,
                       groups: Sequence[tuple[str, str]] | None = None, vmin: float = 0.5) -> list[Path]:
    """``measure`` of every metric (rows) at every threshold (columns), one panel per platform (group).

    The fixed threshold of every metric is outlined with a dashed ink border (the convention of the other figures);
    n/a marks a metric that is not applicable on a platform."""
    groups = groups or [(g, g) for g in sorted(table["platform"].unique())]
    taus = sorted(table["tau"].unique())
    cols = 3
    rows = int(np.ceil(len(groups) / cols))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(rows, cols, figsize=(TEXTWIDTH, 2.25 * rows), constrained_layout=True, squeeze=False)
        for ax, (key, title) in zip(axes.flat, groups):
            part = table[table["platform"] == key]
            grid = part.pivot(index="metric", columns="tau", values=measure).reindex(index=list(ALL_METRICS), columns=taus)
            n = int(part["N"].max()) if not part.empty else 0
            im = ax.pcolormesh(np.arange(len(taus) + 1), np.arange(len(ALL_METRICS) + 1), grid.to_numpy(float),
                               cmap=SIMILARITY_CMAP, vmin=vmin, vmax=1.0, edgecolors="white", linewidth=0.6)
            for i, m in enumerate(ALL_METRICS):
                for j, t in enumerate(taus):
                    v = grid.loc[m, t]
                    text = "n/a" if np.isnan(v) else f"{v:.2f}".lstrip("0")
                    ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=6.5,
                            color="white" if (not np.isnan(v) and v > vmin + 0.62 * (1 - vmin)) else PALETTE["ink"])
                if tau and m in tau and float(tau[m]) in taus:
                    j = taus.index(float(tau[m]))
                    # ink dashes over a white underlay, so the dashed border also shows on the darkest (ink) cells
                    ax.add_patch(plt.Rectangle((j + 0.05, i + 0.05), 0.90, 0.90, fill=False, edgecolor="white", lw=0.8, zorder=3))
                    ax.add_patch(plt.Rectangle((j + 0.05, i + 0.05), 0.90, 0.90, fill=False, edgecolor=PALETTE["ink"], lw=0.8,
                                               ls=(0, (3, 2)), zorder=4))
            ax.set_ylim(len(ALL_METRICS), 0)
            ax.set_xticks(np.arange(len(taus)) + 0.5)
            ax.set_xticklabels([f"{t:.1f}" for t in taus])
            ax.set_yticks(np.arange(len(ALL_METRICS)) + 0.5)
            ax.set_yticklabels([f"$M_{m[1]}$" for m in ALL_METRICS])
            ax.tick_params(length=0)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.set_title(f"{title} ($N={n}$)")
            ax.set_xlabel(r"threshold $\tau$")
        for ax in list(axes.flat)[len(groups):]:
            ax.axis("off")
        cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
        cb.set_label(measure if measure != "f1" else "F1 score"); cb.outline.set_linewidth(0.4)
        fig.legend(handles=[plt.Line2D([], [], color=PALETTE["ink"], lw=0.8, ls=(0, (3, 2)), label=r"fixed threshold $\tau_k$")],
                   loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        return save_figure(fig, path)


def threshold_plots(table: pd.DataFrame, out_dir: Path, tau: Mapping[str, float] | None = None) -> list[Path]:
    """Accuracy, precision and F1 heatmaps (metric x tau) for the platforms in ``table``."""
    written = []
    for measure in ("accuracy", "precision", "f1"):
        written += threshold_heatmaps(table, out_dir / "thresholds" / f"{measure}", measure, tau)
    return written


def latex_classification(table: pd.DataFrame, platform: str, tau: Mapping[str, float] | None = None) -> str:
    """One tabular for a platform: a block of the eight metrics per threshold, best value per block in bold;
    the fixed threshold of each metric is marked with an asterisk."""
    frame = table[table["platform"] == platform]
    lines = ["\\begin{tabular}{clccccrrrrr}", "\\toprule",
             "$\\boldsymbol{\\tau}$ & \\textbf{Metric} & \\textbf{Accuracy} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1}"
             " & \\textbf{TP} & \\textbf{TN} & \\textbf{FP} & \\textbf{FN} & \\textbf{N} \\\\"]
    for t, part in frame.groupby("tau", sort=True):
        part = part.sort_values("metric", key=lambda s_: s_.map(ALL_METRICS.index))
        best = {c: part.loc[part["N"] > 0, c].max() for c in ("accuracy", "precision", "recall", "f1")}
        lines.append("\\midrule")
        for i, (_, r) in enumerate(part.iterrows()):
            cells = ["n/a" if r["N"] == 0 else (f"\\textbf{{{fmt(r[c])}}}" if fmt(r[c]) == fmt(best[c]) else fmt(r[c]))
                     for c in ("accuracy", "precision", "recall", "f1")]
            fixed = "$^{\\ast}$" if tau and r["metric"] in tau and np.isclose(float(tau[r["metric"]]), t) else ""
            first = f"\\multirow{{{len(part)}}}{{*}}{{{t:.2f}}}" if i == 0 else ""
            lines.append(f"{first} & $M_{{{r['metric'][1:]}}}${fixed} & " + " & ".join(cells)
                         + f" & {r['TP']} & {r['TN']} & {r['FP']} & {r['FN']} & {r['N']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def latex_summary(table: pd.DataFrame) -> str:
    """Best accuracy of each metric on each platform with the attaining threshold(s)."""
    platforms = sorted(table["platform"].unique())
    metrics = sorted(table["metric"].unique(), key=ALL_METRICS.index)
    lines = ["\\begin{tabular}{l" + "c" * len(platforms) + "}", "\\toprule",
             "\\textbf{Metric} & " + " & ".join(f"\\textbf{{{p}}}" for p in platforms) + " \\\\", "\\midrule"]
    best_by_platform = {p: table[table["platform"] == p]["accuracy"].max() for p in platforms}
    for m in metrics:
        cells = []
        for p in platforms:
            part = table[(table["platform"] == p) & (table["metric"] == m)]
            acc = part["accuracy"].max()
            if part.empty or np.isnan(acc):
                cells.append("n/a")  # metric not applicable on this platform
                continue
            taus = part.loc[np.isclose(part["accuracy"], acc), "tau"].sort_values()
            span = f"{taus.iloc[0]:.2f}" if len(taus) == 1 else f"{taus.iloc[0]:.2f}--{taus.iloc[-1]:.2f}"
            value = f"\\textbf{{{fmt(acc)}}}" if fmt(acc) == fmt(best_by_platform[p]) else fmt(acc)
            cells.append(f"{value} ({span})")
        lines.append(f"$M_{{{m[1:]}}}$ & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"
