#!/usr/bin/env python3
"""Comparison study on the scenario references: same task across platforms,
different embodiments, different tasks, clustering, and controller invariance.

Reads <results>/{real,sim}/automata and scores.csv (from run_reproduction.sh)
and the dataset index; writes <results>/comparisons/:
  reference_similarity.csv       S_1..S_7 for every ordered pair of first-scenario references
  cross_task_heatmap.{png,pdf}   S_7 between all task references, grouped by task family (numbered)
  cluster_pca.{png,pdf}          principal-component scores of every task reference (x: task, y: score),
                                 coloured by task family; similar tasks share a score
  clusters.csv                   average-linkage cluster membership at the number of task families
  platform_pairs.csv             the same task on two platforms, per task and averaged per platform pair
  embodiments.csv                the same task class with different embodiments
  controllers.csv                reference similarity and cross-controller verification per scenario
  comparisons.{png,pdf}          platform pairs, embodiments, and controllers in one figure
  drawer_microwave_by_scenario.csv
                                 S_1..S_7 between the real drawer-opening and microwave-door references
                                 of every scenario s01..s03 (quoted in the paper for M4)
Two references of the same task (on two platforms, with two embodiments, or under two
controllers) are compared under one specification: the second reference is rebuilt with the
task specification of the first, and the two directions are averaged. References of different
tasks are compared as built, each with its own task specification. Drawer opening and
microwave-door opening are different tasks and are compared as built; because the two real
specifications define the same phases, events and features, the same-task rule (both
directions averaged under each other's specification) gives the same values, which the
CSV header states.
Platform names, task names (reporting.task_name) and metric colours (reporting.METRIC_COLORS)
are those of the paper.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.dataset import Dataset
from automata_metrics.distances import METRIC_KEYS, AutomataDistance
from automata_metrics.pipeline import AutomatonFactory
from automata_metrics.reporting import METRIC_COLORS as COLORS, PALETTE, SIMILARITY_CMAP, STYLE, TEXTWIDTH, save_figure, task_name
from automata_metrics.serialization import load_automaton
from automata_metrics.task_spec import goal_source, resolve_task_spec, spec_key

PLATFORM_LABEL = {"real": "Real", "isaac_sim": "Isaac Sim", "isaac_lab": "Isaac Lab", "mujoco": "MuJoCo",
                  "gym_pybullet_drones": "Gym-PyBullet-Drones", "pyflyt": "PyFlyt", "unity": "Unity"}  # the paper's names
FAMILY = {  # task family of every (platform, task); the order fixes the heatmap layout
    "arm manipulation": ["real/insertion", "real/open_drawer", "real/open_left_cabinet", "real/reaching", "real/stacking",
                         "real/wiping", "real/grasping", "isaac_sim/insertion", "isaac_sim/open_drawer", "isaac_sim/reaching",
                         "isaac_sim/stacking", "isaac_lab/open_drawer", "isaac_lab/reaching", "mujoco/insertion",
                         "mujoco/reaching", "mujoco/stacking"],
    "humanoid manipulation": ["real/g1_trash_pick", "isaac_sim/box_transfer", "mujoco/box_transfer"],
    "mobile manipulation": ["isaac_sim/husky_pick_place", "isaac_lab/husky_pick_place", "isaac_lab/husky_franka_mars"],
    "legged locomotion": ["isaac_sim/stair_climb", "isaac_lab/stair_climb", "mujoco/stair_climb", "isaac_lab/g1_terrain_locomotion",
                          "isaac_sim/go2_stair_climb", "isaac_lab/go2_stiar_climbing", "isaac_lab/department_stair_climbing",
                          "mujoco/go2_stair_climb"],
    "aerial": ["isaac_sim/drone_reaching", "isaac_lab/drone_reaching", "isaac_lab/drone_disturbance", "gym_pybullet_drones/drone_pid",
               "gym_pybullet_drones/drone_rl", "gym_pybullet_drones/drone_landing_ppo", "gym_pybullet_drones/drone_landing_td3",
               "isaac_lab/drone_landing_ppo", "isaac_lab/drone_landing_td3", "pyflyt/pyflyt_quadx_rl", "pyflyt/pyflyt_fixedwing_rl",
               "unity/drone_racing"],
    "navigation": ["isaac_sim/amr_navigation", "isaac_sim/rov_navigation", "isaac_lab/rov_navigation_td3"],
}
SAME_TASK = {  # the same task with the same robot on different platforms
    "insertion": ["real/insertion", "isaac_sim/insertion"],
    "drawer opening": ["real/open_drawer", "isaac_sim/open_drawer", "isaac_lab/open_drawer"],
    "reaching": ["real/reaching", "isaac_sim/reaching", "isaac_lab/reaching"],
    "stacking": ["real/stacking", "isaac_sim/stacking"],
    "G1 stairs": ["isaac_sim/stair_climb", "isaac_lab/stair_climb", "mujoco/stair_climb"],
    "Go2 stairs": ["isaac_sim/go2_stair_climb", "isaac_lab/go2_stiar_climbing", "mujoco/go2_stair_climb"],
    "box transfer": ["isaac_sim/box_transfer", "mujoco/box_transfer"],
    "pick and place": ["isaac_sim/husky_pick_place", "isaac_lab/husky_pick_place"],
    "drone reaching": ["isaac_sim/drone_reaching", "isaac_lab/drone_reaching"],
    "ROV navigation": ["isaac_sim/rov_navigation", "isaac_lab/rov_navigation_td3"],
    "drone landing (PPO)": ["gym_pybullet_drones/drone_landing_ppo", "isaac_lab/drone_landing_ppo"],
    "drone landing (TD3)": ["gym_pybullet_drones/drone_landing_td3", "isaac_lab/drone_landing_td3"],
}
PLATFORM_ORDER = ["isaac_sim", "isaac_lab", "mujoco", "gym_pybullet_drones", "real"]
EMBODIMENTS = [  # (label, a, b): the same task class with a different embodiment, same phase vocabulary
    ("stairs: G1 vs Go2 (MuJoCo)", "mujoco/stair_climb", "mujoco/go2_stair_climb"),
    ("insertion: Franka vs KUKA", "isaac_sim/insertion", "mujoco/insertion"),
    ("reaching: Franka vs KUKA", "isaac_sim/reaching", "mujoco/reaching"),
    ("goal flight: quadrotor vs fixed-wing", "pyflyt/pyflyt_quadx_rl", "pyflyt/pyflyt_fixedwing_rl"),
    ("transport: Husky-Franka vs G1", "isaac_sim/husky_pick_place", "isaac_sim/box_transfer"),
    ("navigation: AMR vs ROV", "isaac_sim/amr_navigation", "isaac_sim/rov_navigation"),
]
CONTROLLERS = [  # (label, a, b): executions of b are verified with the reference of a (and a's specification)
    ("landing: PPO vs TD3 (Gym-PyBullet-Drones)", "gym_pybullet_drones/drone_landing_ppo", "gym_pybullet_drones/drone_landing_td3"),
    ("landing: PPO vs TD3 (Isaac Lab)", "isaac_lab/drone_landing_ppo", "isaac_lab/drone_landing_td3"),
    ("reaching: PID vs PPO (Gym-PyBullet-Drones)", "gym_pybullet_drones/drone_pid", "gym_pybullet_drones/drone_rl"),
    ("ROV: PID (Isaac Sim) vs TD3 (Isaac Lab)", "isaac_sim/rov_navigation", "isaac_lab/rov_navigation_td3"),
]
FAMILY_COLOR = {  # task families: blues and purples for manipulation, greys and the arrow blue for the rest; no orange
    "arm manipulation": PALETTE["blueA"], "humanoid manipulation": PALETTE["purA"], "mobile manipulation": PALETTE["blueB"],
    "legged locomotion": PALETTE["grayD"], "aerial": PALETTE["arr"], "navigation": PALETTE["purB"]}
DRAWER_MICROWAVE = ("real/open_drawer", "real/open_left_cabinet")  # drawer opening vs microwave-door opening, per scenario


def goal_under(config, platform: str, task: str, ex, reference) -> tuple[float, float, float] | None:
    """Goal of ``ex`` as the specification of (platform, task) defines it, taken from ``reference``."""
    source = goal_source(resolve_task_spec(config, spec_key(config, platform, task)))
    if source == "metadata":
        return ex.goal
    last = reference.read().sort_values("time").iloc[-1]
    cols = ("pos_x", "pos_y", "pos_z") if source == "reference_final" else ("object_pos_x", "object_pos_y", "object_pos_z")
    return tuple(float(last[c]) for c in cols) if all(c in last.index and pd.notna(last[c]) for c in cols) else None


def key_of(ex) -> str:
    return f"{ex.platform}/{ex.task}"


def label_of(key: str) -> str:
    platform, task = key.split("/")
    return f"{task_name(task)} ({PLATFORM_LABEL[platform]})"


def save(fig, out: Path, name: str) -> None:
    save_figure(fig, out / name)


UNIFIED = ("M6", "M3", "M4", "M7")  # structure, timing, physical features, composite


def bars(ax, rows: list[tuple[str, dict[str, float]]], title: str, metrics: tuple[str, ...] = UNIFIED,
         spread: list[dict[str, tuple[float, float]]] | None = None) -> None:
    """Grouped bars: one group per row label, one bar per metric; optional (low, high) whiskers."""
    width = 0.8 / len(metrics)
    for j, m in enumerate(metrics):
        x = np.arange(len(rows)) + (j - (len(metrics) - 1) / 2) * width
        vals = np.array([r[1].get(m, np.nan) for r in rows])
        ax.bar(x, vals, width, color=COLORS[m], label=f"$M_{m[1]}$", zorder=2)
        if spread is not None:
            lo = np.array([sp[m][0] for sp in spread]); hi = np.array([sp[m][1] for sp in spread])
            ax.errorbar(x, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor=PALETTE["ink"], elinewidth=0.5, capsize=1.2,
                        capthick=0.5, zorder=3)
    ax.axhline(np.exp(-1), color=PALETTE["grayD"], lw=0.7, ls=":", zorder=1)
    ax.set_xticks(np.arange(len(rows)))
    # vertical labels, wrapped onto two lines where long, so that they stay at the text size of the figure
    ax.set_xticklabels([textwrap.fill(r[0], 20, break_long_words=False, break_on_hyphens=False) for r in rows],
                       rotation=90, ha="center", va="top", fontsize=6.5, linespacing=1.1)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylim(0.3, 1.02); ax.set_title(title)
    ax.grid(axis="y", alpha=0.3, zorder=0)


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--results", required=True, type=Path, help="folder with real/ and sim/ (run_reproduction.sh output)")
    args = p.parse_args()
    config = load_config(args.config)
    tau = config.get("evaluation", {}).get("tau", {})
    metric = AutomataDistance(config)
    data = Dataset(args.dataset)
    out = args.results / "comparisons"; out.mkdir(parents=True, exist_ok=True)
    automata_dir = {"real": args.results / "real" / "automata"}
    sim_dir = args.results / "sim" / "automata"

    def automaton(ex):
        folder = automata_dir["real"] if ex.platform == "real" else sim_dir
        return load_automaton(folder / f"{ex.execution_id}.automaton.json")

    refs = {}  # (platform/task, scenario) -> (execution, automaton)
    for ex in data.executions():
        if ex.is_reference:
            refs[(key_of(ex), ex.scenario)] = (ex, automaton(ex))
    first = {k: v for (k, s), v in refs.items() if s == min(sc for (kk, sc) in refs if kk == k)}
    order = [k for ks in FAMILY.values() for k in ks if k in first]
    missing = [k for k in first if k not in order]
    order += sorted(missing)
    n = len(order)

    factory = AutomatonFactory(config)
    rebuilt = {}  # (execution id, platform/task of the specification) -> automaton

    def under(ex, spec: str):
        """Automaton of reference ``ex`` built with the specification of ``spec``."""
        if spec == key_of(ex):
            return automaton(ex)
        if (ex.execution_id, spec) not in rebuilt:
            platform, task = spec.split("/")
            rebuilt[(ex.execution_id, spec)] = factory.build(ex.read(), ex.execution_id, task,
                                                             goal_under(config, platform, task, ex, ex), platform)
        return rebuilt[(ex.execution_id, spec)]

    def reference_scores(ex_a, ex_b) -> dict[str, float]:
        """S_k of two references, each scored with its own specification and the other rebuilt with it; averaged."""
        ab = metric.compare(automaton(ex_a), under(ex_b, key_of(ex_a))).metric_scores
        ba = metric.compare(automaton(ex_b), under(ex_a, key_of(ex_b))).metric_scores
        return {m: float(np.nanmean([ab[m], ba[m]])) for m in METRIC_KEYS}

    # ---- all ordered pairs of first-scenario references
    shared = {frozenset((a, b)) for keys in SAME_TASK.values() for a in keys for b in keys} \
        | {frozenset((a, b)) for _, a, b in EMBODIMENTS + CONTROLLERS}
    S = {m: np.full((n, n), np.nan) for m in METRIC_KEYS}
    rows = []
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            r = metric.compare(first[a][1], under(first[b][0], a) if frozenset((a, b)) in shared else first[b][1])
            for m in METRIC_KEYS:
                S[m][i, j] = r.metric_scores[m]
            rows.append({"reference": a, "query": b, **{f"S_{m}": r.metric_scores[m] for m in METRIC_KEYS}})
    pd.DataFrame(rows).to_csv(out / "reference_similarity.csv", index=False, float_format="%.6f")

    # ---- cross-task heatmap (S_7, symmetrised); tasks numbered, names on the rows
    sym = np.nanmean(np.stack([S["M7"], S["M7"].T]), axis=0)
    fam_of = {k: fam for fam, keys in FAMILY.items() for k in keys}
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 6.4))
    im = ax.pcolormesh(np.arange(n + 1) - 0.5, np.arange(n + 1) - 0.5, sym, cmap=SIMILARITY_CMAP, vmin=0.35, vmax=1.0,
                       edgecolors="none", rasterized=False)
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5); ax.set_aspect("equal")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([str(i + 1) for i in range(n)], rotation=90, fontsize=6.5)
    ax.set_yticklabels([f"{label_of(k)}  {i + 1}" for i, k in enumerate(order)], fontsize=6.5)
    ax.tick_params(length=1.5, pad=1)
    for ticks in (ax.get_yticklabels(), ax.get_xticklabels()):
        for tick, k in zip(ticks, order):
            tick.set_color(FAMILY_COLOR.get(fam_of.get(k, ""), PALETTE["ink"]))
    pos = 0
    for fam, keys in FAMILY.items():
        size = sum(1 for k in keys if k in first)
        if size:
            ax.add_patch(plt.Rectangle((pos - 0.5, pos - 0.5), size, size, fill=False, edgecolor=FAMILY_COLOR[fam], lw=1.2))
            pos += size
    for side in ax.spines.values():
        side.set_linewidth(0.5)
    handles = [plt.Line2D([], [], marker="s", ls="", color=FAMILY_COLOR[f], label=f) for f in FAMILY]
    ax.legend(handles=handles, ncol=3, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handletextpad=0.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("composite similarity $S_7$", fontsize=8); cb.ax.tick_params(labelsize=7)
    save(fig, out, "cross_task_heatmap")

    # ---- clustering: principal components of the similarity profiles, one score per task
    d = 1.0 - sym
    np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(d, checks=False), method="average")
    clusters = fcluster(Z, t=len(FAMILY), criterion="maxclust")
    pd.DataFrame({"task": order, "family": [fam_of.get(k, "") for k in order], "cluster": clusters}) \
        .sort_values(["cluster", "family"]).to_csv(out / "clusters.csv", index=False)
    X = sym - sym.mean(axis=0, keepdims=True)
    U, sv, Vt = np.linalg.svd(X, full_matrices=False)
    scores = X @ Vt[:2].T
    explained = sv[:2] ** 2 / np.sum(sv ** 2)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(TEXTWIDTH, 3.6), sharex=True, constrained_layout=True)
        x = np.arange(n)
        for ax, comp in zip(axes, (0, 1)):
            for fam, keys in FAMILY.items():
                members = [idx_ for idx_, k in enumerate(order) if k in keys]
                if not members:
                    continue
                ax.hlines(np.mean(scores[members, comp]), min(members) - 0.4, max(members) + 0.4, color=FAMILY_COLOR[fam], lw=1.0, alpha=0.6)
                ax.scatter(x[members], scores[members, comp], s=14, color=FAMILY_COLOR[fam], label=fam, zorder=3, edgecolor="white", linewidth=0.4)
            ax.set_ylabel(f"PC{comp + 1} ({explained[comp]:.0%})")
            ax.tick_params(labelsize=6.5, length=1.5, pad=1)
            ax.grid(axis="y", alpha=0.3, lw=0.5)
            pos = 0
            for fam, keys in FAMILY.items():
                size = sum(1 for k in keys if k in first)
                if size and pos:
                    ax.axvline(pos - 0.5, color=PALETTE["grayD"], lw=0.5, ls=":")
                pos += size
        axes[0].legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handletextpad=0.1, columnspacing=0.8)
        axes[1].set_xticks(x); axes[1].set_xticklabels([str(i + 1) for i in range(n)], fontsize=6.5)
        axes[1].set_xlim(-0.7, n - 0.3)
        axes[1].set_xlabel("task reference (grouped by task family)")
        save(fig, out, "cluster_pca")

    idx = {k: i for i, k in enumerate(order)}

    def pair_scores(a: str, b: str) -> dict[str, float]:
        return reference_scores(first[a][0], first[b][0])

    # ---- the same task on two platforms, averaged per platform pair
    prows = []
    for name, keys in SAME_TASK.items():
        keys = sorted((k for k in keys if k in idx), key=lambda k: PLATFORM_ORDER.index(k.split("/")[0]))
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                prows.append({"task": name, "platform_a": a.split("/")[0], "platform_b": b.split("/")[0],
                              "reference_a": a, "reference_b": b, **{f"S_{m}": v for m, v in pair_scores(a, b).items()}})
    ptab = pd.DataFrame(prows)
    ptab["pair"] = ptab.platform_a.map(PLATFORM_LABEL) + " vs " + ptab.platform_b.map(PLATFORM_LABEL)
    ptab.to_csv(out / "platform_pairs.csv", index=False, float_format="%.6f")
    pgroups = ptab.groupby("pair", sort=False)
    porder = pgroups["S_M7"].mean().sort_values(ascending=False).index
    platform_rows = [(f"{pair} ({len(pgroups.get_group(pair))})", {m: pgroups.get_group(pair)[f"S_{m}"].mean() for m in METRIC_KEYS})
                     for pair in porder]
    def sd_band(v: pd.Series) -> tuple[float, float]:  # +-1 standard deviation over the tasks, within the observed range
        return max(v.mean() - v.std(ddof=0), v.min()), min(v.mean() + v.std(ddof=0), v.max())

    platform_spread = [{m: sd_band(pgroups.get_group(pair)[f"S_{m}"]) for m in METRIC_KEYS} for pair in porder]

    # ---- embodiments
    erows = sorted(((label, pair_scores(a, b)) for label, a, b in EMBODIMENTS if a in idx and b in idx), key=lambda r: -r[1]["M7"])
    pd.DataFrame([{"pair": label, **{f"S_{m}": v for m, v in sc.items()}} for label, sc in erows]) \
        .to_csv(out / "embodiments.csv", index=False, float_format="%.6f")

    # ---- controllers: reference similarity and cross-controller verification
    crows = []
    for label, a, b in CONTROLLERS:
        if a not in idx or b not in idx:
            continue
        pa, ta = a.split("/"); pb, tb = b.split("/")
        for scenario in sorted({s for (k, s) in refs if k == a}):
            if (b, scenario) not in refs:
                continue
            ref_a, auto_a = refs[(a, scenario)]
            ref_b, auto_b = refs[(b, scenario)]
            sim_ref = reference_scores(ref_a, ref_b)
            # executions of b, built with a's specification, verified against a's reference
            own = {m: [] for m in METRIC_KEYS}; cross = {m: [] for m in METRIC_KEYS}; outcomes = []
            for ex in data.executions(platform=pb, task=tb, scenario=scenario):
                if ex.is_reference:
                    continue
                query = factory.build(ex.read(), ex.execution_id, ta, goal_under(config, pa, ta, ex, ref_a), pa)
                rc = metric.compare(auto_a, query).metric_scores
                ro = metric.compare(auto_b, automaton(ex)).metric_scores
                for m in METRIC_KEYS:
                    cross[m].append(rc[m]); own[m].append(ro[m])
                outcomes.append(ex.success)
            y = np.array(outcomes)
            row = {"pair": label, "reference_task": a, "verified_task": b, "scenario": scenario, "n": int(len(y))}
            for m in METRIC_KEYS:
                t = float(tau.get(m, 0.7))
                xo, xc = np.array(own[m], float), np.array(cross[m], float)
                row[f"S_{m}_references"] = sim_ref[m]
                row[f"acc_{m}_own_reference"] = float(np.mean((xo[~np.isnan(xo)] >= t) == y[~np.isnan(xo)])) if (~np.isnan(xo)).any() else np.nan
                row[f"acc_{m}_cross_reference"] = float(np.mean((xc[~np.isnan(xc)] >= t) == y[~np.isnan(xc)])) if (~np.isnan(xc)).any() else np.nan
            crows.append(row)
    ctab = pd.DataFrame(crows)
    ctab.to_csv(out / "controllers.csv", index=False, float_format="%.6f")
    agg = ctab.groupby("pair", sort=False).mean(numeric_only=True)
    crows_ = [(pair, {m: agg.loc[pair, f"S_{m}_references"] for m in METRIC_KEYS}) for pair in agg.index]

    # ---- one figure: platform pairs, embodiments, controllers (drawn at the printed size, text >= 6.5 pt)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 3.0), sharey=True, constrained_layout=True,
                                 gridspec_kw={"width_ratios": [len(platform_rows), len(erows), len(crows_)]})
        bars(axes[0], platform_rows, "(a) same task, two platforms (mean over tasks)", spread=platform_spread)
        bars(axes[1], erows, "(b) same task class, two embodiments")
        bars(axes[2], crows_, "(c) same task, two controllers")
        axes[0].set_ylabel("similarity $S_k$ between references")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, [f"{l} ({n_})" for l, n_ in zip(labels, ("structure", "timing", "physical", "composite"))],
                   ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        save(fig, out, "comparisons")

    # ---- drawer opening vs microwave-door opening (real), reference against reference, per scenario
    a, b = DRAWER_MICROWAVE
    drows = []
    for scenario in sorted({s for (k, s) in refs if k == a} & {s for (k, s) in refs if k == b}):
        ex_a, ex_b = refs[(a, scenario)][0], refs[(b, scenario)][0]
        built = metric.compare(automaton(ex_a), automaton(ex_b)).metric_scores  # different tasks: as built
        same_task = reference_scores(ex_a, ex_b)  # the same-task rule, for the record
        drows.append({"scenario": scenario, "reference_a": ex_a.execution_id, "reference_b": ex_b.execution_id,
                      **{f"S_{m}": built[m] for m in METRIC_KEYS},
                      "max_abs_diff_same_task_rule": max(abs(built[m] - same_task[m]) for m in METRIC_KEYS)})
    dtab = pd.DataFrame(drows)
    with open(out / "drawer_microwave_by_scenario.csv", "w") as f:
        f.write(f"# S_k between the real references of {task_name('open_drawer')} ({a}) and {task_name('open_left_cabinet')} ({b})"
                " per scenario, compared as built (different tasks, each reference with its own task specification).\n"
                "# max_abs_diff_same_task_rule: largest |difference| to the same-task rule (each reference rebuilt with the other's"
                " specification, both directions averaged); 0 means the two rules give the same values.\n")
        dtab.to_csv(f, index=False, float_format="%.6f")
    print("drawer opening vs microwave door, S_k per scenario (as built):")
    for _, r in dtab.iterrows():
        print(f"  {r.scenario}: " + ", ".join(f"{m}={r[f'S_{m}']:.3f}" for m in METRIC_KEYS)
              + f"  (same-task rule differs by at most {r.max_abs_diff_same_task_rule:.1e})")
    print(f"{n} task references; {len(ptab)} same-task platform pairs; {len(erows)} embodiment pairs; {len(ctab)} controller rows -> {out}")


if __name__ == "__main__":
    main()
