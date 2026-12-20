#!/usr/bin/env python3
"""Example figure: from the measured signals of one execution to its timed
automaton (paper Section 4, Fig. 2).

The reference execution of the given task and scenario is passed through the
pipeline stage by stage (preprocessing, event detection, segmentation, automaton
construction). The top panels show the signals the task specification's events
are defined on, with the fixed thresholds, the detected events and the phases;
the bottom panel draws the resulting automaton: one state per phase with its
clock interval and physical features, transitions labelled by their event.
Writes <out>/automaton_example_<task>.{png,pdf} and prints the execution chosen.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.dataset import Dataset
from automata_metrics.pipeline import AutomatonFactory
from automata_metrics.reporting import PALETTE, STYLE, TEXTWIDTH, save_figure
from automata_metrics.task_spec import phase_value, resolve_task_spec, spec_key

# Derived signals (preprocessing.compute_features): axis label, unit, display scale.
SIGNALS = {
    "ee_speed": ("EE speed", "m/s", 1.0),
    "tilt": ("tilt", "deg", 180.0 / np.pi),
    "goal_distance": ("distance to goal", "m", 1.0),
    "force_mag": ("force norm", "N", 1.0),
    "torque_mag": ("moment norm", "N m", 1.0),
    "object_goal_distance": ("object-goal distance", "m", 1.0),
}
# State features phi(s) (segmentation._phase_features): short label, unit, display scale; in display priority.
FEATURES = {
    "ee_displacement": (r"$\Delta p$", "m", 1.0),
    "max_tilt": ("tilt$_{\\max}$", "deg", 180.0 / np.pi),
    "mean_force": (r"$\bar F$", "N", 1.0),
    "max_force": (r"$F_{\max}$", "N", 1.0),
    "mean_ee_speed": (r"$\bar v$", "m/s", 1.0),
    "object_displacement": (r"$\Delta p_{obj}$", "m", 1.0),
    "exit_z": (r"$z_{exit}$", "m", 1.0),
}
BANDS = [PALETTE["blueC"], "#B9D7F3"]  # alternating blue tints: a successful reference, never orange


def event_signals(spec: dict) -> dict[str, list[tuple[str, float]]]:
    """signal -> [(event name, threshold)] for the events that start a phase (the task template)."""
    ev_cfg = spec.get("events", {}) or {}
    starters = list(spec.get("template") or (spec.get("phase_events") or {}).keys())
    out: dict[str, list[tuple[str, float]]] = {}
    for name in starters:
        if name in ("motion_start", "motion_onset"):
            out.setdefault("ee_speed", []).append((name, float((ev_cfg.get("motion") or {}).get("speed_on", 0.01))))
        elif name == "contact_onset":
            out.setdefault("force_mag", []).append((name, float((ev_cfg.get("contact") or {}).get("force_on", 3.0))))
        elif name in (ev_cfg.get("predicates") or {}):
            pred = ev_cfg["predicates"][name]
            out.setdefault(str(pred["signal"]), []).append((name, float(pred["value"])))
    return out


def fmt(value: float, unit: str) -> str:
    digits = 0 if unit == "deg" else (3 if abs(value) < 1 else 2)
    return f"{value:.{digits}f} {unit}"


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--platform", default="real")
    p.add_argument("--task", default="open_drawer")
    p.add_argument("--scenario", default="s01")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    out = args.out or (args.results / "comparisons"); out.mkdir(parents=True, exist_ok=True)

    data = Dataset(args.dataset)
    ref = next(e for e in data.executions(platform=args.platform, task=args.task, scenario=args.scenario) if e.is_reference)
    factory = AutomatonFactory(load_config(args.config))
    key = spec_key(factory.config, ref.platform, ref.task)
    spec = resolve_task_spec(factory.config, key)
    # The stages of AutomatonFactory.build, kept apart so that the intermediate products can be drawn.
    trajectory = factory.preprocessor.from_dataframe(ref.read(), ref.execution_id, key, spec=spec, goal=factory.goal_for(ref, ref))
    features = factory.preprocessor.compute_features(trajectory)
    events = factory.detector.detect(trajectory, features, spec)
    segments = factory.segmenter.segment(trajectory, features, events, spec)
    automaton = factory.build_execution(ref, ref)
    assert [s.label for s in segments] == [automaton.states[i].label for i in automaton.states]

    signals = event_signals(spec)
    panels = [s for s in signals if s in features][:3]
    starters = {name for lst in signals.values() for name, _ in lst}
    phase_events = [e for e in events.events if e.name in starters and any(s.entry_event == e.name and s.start_idx == e.index for s in segments)]
    other_events = [e for e in events.events if e not in phase_events]
    t = trajectory.time
    t0, t1 = float(t[0]), float(t[-1])
    weights = spec.get("feature_weights", {}) or {}
    shown = [f for f in FEATURES if f in automaton.feature_names and float(weights.get(f, 1.0)) > 0.0][:2]

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(TEXTWIDTH, 3.4))
        gs = fig.add_gridspec(len(panels) + 1, 1, height_ratios=[1.0] * len(panels) + [1.7], hspace=0.12,
                              left=0.065, right=0.995, top=0.90, bottom=0.01)
        axes = [fig.add_subplot(gs[i, 0]) for i in range(len(panels))]
        for ax in axes[1:]:
            ax.sharex(axes[0])

        # Signals, thresholds, events and phases.
        for ax, sig in zip(axes, panels):
            label, unit, scale = SIGNALS[sig]
            ax.plot(t, features[sig] * scale, color=PALETTE["ink"], lw=0.8, zorder=4)
            preds = spec.get("events", {}).get("predicates") or {}
            for j, (name, thr) in enumerate(signals[sig]):
                ax.axhline(thr * scale, color=PALETTE["grayD"], lw=0.7, ls=(0, (3, 2)), zorder=3)
                op = r"$\leq$" if str(preds.get(name, {}).get("op", ">=")) == "<=" else r"$\geq$"
                # The first threshold is labelled at the start of the record, a second one at its end.
                ax.annotate(f"{op} {fmt(thr * scale, unit)}", xy=(t0 + 0.008 * (t1 - t0) if j == 0 else t1 - 0.008 * (t1 - t0), thr * scale),
                            xytext=(0, 1.5), textcoords="offset points", ha="left" if j == 0 else "right", va="bottom", fontsize=6,
                            color=PALETTE["grayD"], zorder=5, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.7))
            ax.set_ylabel(f"{label}\n({unit})")
            ax.set_xlim(t0, t1)
            ax.grid(axis="y", alpha=0.4)
            for k, seg in enumerate(segments):
                ax.axvspan(seg.start_time, seg.end_time, color=BANDS[k % len(BANDS)], alpha=0.55, lw=0, zorder=0)
            for e in other_events:
                ax.axvline(e.time, color=PALETTE["grayD"], lw=0.5, ls=(0, (1, 1.5)), zorder=2)
            for e in phase_events:
                ax.axvline(e.time, color=PALETTE["purA"], lw=0.8, zorder=3)
            ax.tick_params(labelbottom=False)
        axes[-1].tick_params(labelbottom=True)
        axes[-1].set_xlabel("time (s)", labelpad=1.5)  # the automaton axes below leaves room for it (y > 1 is empty)
        # Event names above the top panel, phase labels inside the bands.
        top = axes[0]
        for k, e in enumerate(phase_events):  # two staggered rows so that close events stay legible
            top.annotate(e.name.replace("_", " "), xy=(e.time, 1.0), xycoords=("data", "axes fraction"), xytext=(1.5, 2 + 8.5 * (k % 2)),
                         textcoords="offset points", ha="left", va="bottom", fontsize=6, color=PALETTE["purA"])
        span = t1 - t0
        for seg in segments:
            width = seg.end_time - seg.start_time
            mid = 0.5 * (seg.start_time + seg.end_time)
            narrow = width / span < 0.06
            top.text(mid, 0.06 if narrow else 0.93, seg.label, transform=top.get_xaxis_transform(), ha="center",
                     va="bottom" if narrow else "top", fontsize=6.5, rotation=90 if narrow else 0, color=PALETTE["ink"],
                     fontweight="bold", zorder=6, bbox=None if narrow else dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        if other_events:
            top.plot([], [], color=PALETTE["grayD"], lw=0.5, ls=(0, (1, 1.5)), label="other detected events")
            top.plot([], [], color=PALETTE["purA"], lw=0.8, label="phase-starting events")
            top.plot([], [], color=PALETTE["grayD"], lw=0.7, ls=(0, (3, 2)), label=r"fixed thresholds $\epsilon^{\mathrm{det}}$")
            top.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.36), fontsize=6, handlelength=2.2, columnspacing=1.2)

        # The automaton: a left-to-right chain of states.
        ax = fig.add_subplot(gs[-1, 0])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.2); ax.axis("off")  # the band y in [1, 1.2] stays empty: it holds the x label above
        ids = list(automaton.states)
        n = len(ids)
        gap, bh, lead = 0.082, 0.84, 0.03  # gap between boxes, box height, initial arrow
        bw = (1.0 - lead - gap * (n - 1) - 0.004) / n
        clock = automaton.clocks[0]
        for k, sid in enumerate(ids):
            st = automaton.states[sid]
            x0 = lead + k * (bw + gap)
            ax.add_patch(FancyBboxPatch((x0, 0.5 - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.015",
                                        fc=BANDS[k % len(BANDS)], ec=PALETTE["purA"], lw=0.9, mutation_aspect=1.0 / 3.2 * 1.45 * 1.0, zorder=2))
            lo, hi = st.duration.interval()
            lines = [f"${clock} \\in [{lo:.2f},\\,{hi:.2f}]$ s"]
            for f in shown:
                if f in st.features:
                    lab, unit, scale = FEATURES[f]
                    lines.append(f"{lab} = {fmt(st.features[f] * scale, unit)}")
            ax.text(x0 + bw / 2, 0.5 + bh / 2 - 0.1, st.label, ha="center", va="top", fontsize=7, fontweight="bold", color=PALETTE["ink"], zorder=3)
            ax.text(x0 + bw / 2, 0.5 + bh / 2 - 0.36, "\n".join(lines), ha="center", va="top", fontsize=6, color=PALETTE["ink"], linespacing=1.25, zorder=3)
            if k == 0:  # initial state
                ax.add_patch(FancyArrowPatch((0.0, 0.5), (x0, 0.5), arrowstyle="-|>", mutation_scale=7, color=PALETTE["arr"], lw=0.9, shrinkA=0, shrinkB=0.5))
        for k, tr in enumerate(automaton.transitions):
            xa = lead + k * (bw + gap) + bw
            xb = xa + gap
            ax.add_patch(FancyArrowPatch((xa, 0.5), (xb, 0.5), arrowstyle="-|>", mutation_scale=7, color=PALETTE["arr"], lw=0.9, zorder=3,
                                         shrinkA=0, shrinkB=0.5))
            ax.text(0.5 * (xa + xb), 0.55, tr.event.replace("_", "\n"), ha="center", va="bottom", fontsize=6, color=PALETTE["purA"], linespacing=1.0, zorder=4)
            ax.text(0.5 * (xa + xb), 0.45, f"${clock}$ := 0", ha="center", va="top", fontsize=6, color=PALETTE["arr"], zorder=4)
        save_figure(fig, out / f"automaton_example_{args.task}")
    print("chosen:", ref.execution_id, "| phases:", " -> ".join(s.label for s in segments),
          "| events:", [(e.name, round(e.time, 3)) for e in phase_events], "| signals:", panels, "| features:", shown)


if __name__ == "__main__":
    main()
