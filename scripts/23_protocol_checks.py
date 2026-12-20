#!/usr/bin/env python3
"""Protocol checks reported in the paper (Section 6, Table 2).

Writes to <results>/protocol/:
  fixed_tau_table.tex        paper Table 2: accuracy at the fixed thresholds tau_k, per platform group,
                             development scenario s01 and held-out scenarios s02/s03 apart (pooled over
                             executions), and the two single-scenario real tasks
  fixed_tau_table.csv        the same numbers
  success_variation.csv      per task: how successful executions differ from the scenario reference
                             (median over the first three successes of every scenario of the standard
                             deviation of the pos_x difference, and its lag-1 autocorrelation);
                             "varied" = smooth (lag-1 > 0.9) and above 5 mm, i.e. more than sensor noise
  varied_subset.csv          held-out accuracy (baseline protocol) on varied vs. near-repeat tasks
  same_sequence_failures.csv failures whose detected phase sequence equals the reference's, with the
                             verdict of every metric at its fixed threshold
  failure_modes.csv          detection rate at the fixed thresholds per platform and failure mode
  task_spec_table.tex        dataset documentation: size of every task specification Theta_i
  timing.csv                 wall-clock time to build one automaton and to compare two
  checks.json                every scalar quoted in the text
usage: 23_protocol_checks.py --dataset <Dataset> --results <Logs/results>
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from _common import parser

from automata_metrics.config import load_config
from automata_metrics.dataset import Dataset
from automata_metrics.distances import AutomataDistance
from automata_metrics.pipeline import AutomatonFactory
from automata_metrics.reporting import fmt
from automata_metrics.task_spec import spec_key

GROUP = {"real": "real", "isaac_sim": "isaac_sim", "mujoco": "mujoco", "isaac_lab": "isaac_lab",
         "gym_pybullet_drones": "drones", "pyflyt": "drones", "unity": "unity"}
GROUP_NAME = {"real": "Real robot", "isaac_sim": "Isaac Sim", "mujoco": "MuJoCo", "isaac_lab": "Isaac Lab",
              "drones": "Gym-PyBullet-Drones / PyFlyt", "unity": "Unity"}
METRICS = ["M1", "M2", "M3", "M4", "M5", "M7", "M8"]
NAMES = {"M1": "$M_1$/$M_6$", "M2": "$M_2$", "M3": "$M_3$", "M4": "$M_4$", "M5": "$M_5$", "M7": "$M_7$", "M8": "$M_8$"}


def load_scores(results: Path, tau: dict) -> pd.DataFrame:
    s = pd.concat([pd.read_csv(results / g / "scores.csv", dtype={"scenario": str}) for g in ("real", "sim")])
    n = s.groupby(["platform", "task"])["scenario"].nunique()
    s["multi"] = s.set_index(["platform", "task"]).index.map(n).to_numpy() > 1
    s["group"] = s["platform"].map(GROUP)
    s["split"] = np.where(~s["multi"], "single", np.where(s["scenario"] == "s01", "development", "held-out"))
    y = s["outcome"] == "success"
    for m in tau:
        s[f"ok_{m}"] = (s[f"S_{m}"] >= tau[m]) == y
    return s


def fixed_tau_table(s: pd.DataFrame, out: Path) -> dict:
    rows = []
    for split in ("development", "held-out"):
        for g in GROUP_NAME:
            h = s[(s["split"] == split) & (s["group"] == g)]
            rows.append(dict(split=split, group=g, N=len(h), **{m: h[f"ok_{m}"].mean() for m in METRICS}))
    for task, name in (("g1_trash_pick", "G1 bag picking"), ("grasping", "Franka--Allegro grasping")):
        h = s[(s["split"] == "single") & (s["task"] == task)]
        rows.append(dict(split="single", group=name, N=len(h), **{m: h[f"ok_{m}"].mean() for m in METRICS}))
    t = pd.DataFrame(rows)
    t.to_csv(out / "fixed_tau_table.csv", index=False, float_format="%.6f")
    lines = ["\\begin{tabular}{l" + "c" * (len(METRICS) + 1) + "}", "\\toprule",
             "\\textbf{Platform} & $N$ & " + " & ".join(NAMES[m] for m in METRICS) + " \\\\"]
    heads = {"development": "Development scenario (scenario~1, thresholds chosen here)",
             "held-out": "Held-out scenarios (scenarios 2 and 3)",
             "single": "Single-scenario real tasks (no held-out scenario)"}
    for split in ("held-out", "development", "single"):
        part = t[t["split"] == split]
        lines += ["\\midrule", f"\\multicolumn{{{len(METRICS) + 2}}}{{l}}{{\\emph{{{heads[split]}}}}} \\\\"]
        for r in part.itertuples():
            vals = [getattr(r, m) for m in METRICS]
            best = max(fmt(v) for v in vals)
            cells = [f"\\textbf{{{fmt(v)}}}" if fmt(v) == best else fmt(v) for v in vals]
            lines.append(f"\\quad {GROUP_NAME.get(r.group, r.group)} & {r.N} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "fixed_tau_table.tex").write_text("\n".join(lines) + "\n")
    per_task = s[s["split"] == "held-out"].groupby(["platform", "task"])[[f"ok_{m}" for m in METRICS]].mean()
    single = s[s["split"] == "single"].groupby(["platform", "task"])[[f"ok_{m}" for m in METRICS]].mean()
    all_tasks = pd.concat([per_task, single])
    return {"heldout_per_task_mean": {m: float(per_task[f"ok_{m}"].mean()) for m in METRICS},
            "heldout_per_task_min": {m: float(per_task[f"ok_{m}"].min()) for m in METRICS},
            "tasks_at_least_095": {m: int((all_tasks[f"ok_{m}"] >= 0.95).sum()) for m in METRICS},
            "n_tasks": int(len(all_tasks)), "n_heldout_executions": int((s["split"] == "held-out").sum()),
            "franka_heldout_fixed_tau": {m: float(s[(s["split"] == "held-out") & (s["platform"] == "real")][f"ok_{m}"].mean())
                                         for m in METRICS},
            "real_all_except_g1_fixed_tau": {m: float(s[(s["platform"] == "real") & (s["task"] != "g1_trash_pick")][f"ok_{m}"].mean())
                                             for m in METRICS}}


def bootstrap(values: np.ndarray, n: int = 5000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, len(values)).mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def success_variation(dataset: Dataset, out: Path) -> pd.DataFrame:
    rows = []
    for (platform, task, scen), ex in sorted(dataset.scenarios().items()):
        ref = next(e for e in ex if e.is_reference).read()
        if "pos_x" not in ref:
            continue
        for e in [e for e in ex if not e.is_reference and e.outcome == "success"][:3]:
            x = e.read()
            n = min(len(ref), len(x))
            d = x["pos_x"].to_numpy()[:n] - ref["pos_x"].to_numpy()[:n]
            d = d - d.mean()
            lag1 = float(np.dot(d[:-1], d[1:]) / max(np.dot(d, d), 1e-12))
            rows.append(dict(platform=platform, task=task, scenario=scen, lag1=lag1, diff_std_m=float(d.std()),
                             duration_ratio=len(x) / len(ref)))
    r = pd.DataFrame(rows)
    t = r.groupby(["platform", "task"]).agg(lag1=("lag1", "median"), diff_std_mm=("diff_std_m", lambda v: 1000 * v.median()),
                                             duration_ratio=("duration_ratio", "median")).reset_index()
    t["varied"] = (t["lag1"] > 0.9) & (t["diff_std_mm"] > 5)
    t.to_csv(out / "success_variation.csv", index=False, float_format="%.6f")
    return t


def varied_subset(results: Path, variation: pd.DataFrame, out: Path) -> dict:
    p = pd.read_csv(results / "baselines" / "baseline_per_task.csv")
    p = p[~p["single_scenario"]].merge(variation[["platform", "task", "varied"]], on=["platform", "task"])
    t = p.groupby(["varied", "method"])[["acc_protocol", "auroc"]].mean().reset_index()
    t["tasks"] = p.groupby(["varied", "method"]).size().to_numpy()
    t.to_csv(out / "varied_subset.csv", index=False, float_format="%.6f")
    return {f"{'varied' if v else 'near_repeat'}": {r.method: [round(r.acc_protocol, 6), round(r.auroc, 6)]
                                                     for r in t[t["varied"] == v].itertuples()} for v in (True, False)}


def same_sequence(s: pd.DataFrame, tau: dict, out: Path) -> dict:
    f = s[s["outcome"] == "failure"]
    same = f[f["phases"] == f["reference_phases"]].copy()
    for m in tau:
        same[f"detected_{m}"] = same[f"S_{m}"] < tau[m]
    same.to_csv(out / "same_sequence_failures.csv", index=False, float_format="%.6f")
    succ = s[s["outcome"] == "success"]
    return {"failures": int(len(f)), "same_sequence": int(len(same)),
            "same_sequence_by_platform": same["platform"].value_counts().to_dict(),
            "real_failures": int((f["platform"] == "real").sum()),
            "detected": {m: int(same[f"detected_{m}"].sum()) for m in tau},
            "false_rejections_on_successes": {m: int((succ[f"S_{m}"] < tau[m]).sum()) for m in tau},
            "successes": int(len(succ)),
            "phase_sequence_match_accuracy": float(((s["phases"] == s["reference_phases"]) == (s["outcome"] == "success")).mean()),
            "M1_equals_M6": bool(np.allclose(s["S_M1"], s["S_M6"])),
            "S1_ge_tau_iff_same_sequence": float(((s["S_M1"] >= tau["M1"]) == (s["phases"] == s["reference_phases"])).mean())}


def failure_modes(dataset_root: Path, s: pd.DataFrame, tau: dict, out: Path) -> None:
    meta = pd.read_parquet(dataset_root / "metadata.parquet")[["execution_id", "failure_mode"]]
    f = s[s["outcome"] == "failure"].merge(meta, on="execution_id")
    f["failure_mode"] = f["failure_mode"].fillna("not recorded")
    for m in ("M1", "M4", "M7"):
        f[f"detected_{m}"] = f[f"S_{m}"] < tau[m]
    t = f.groupby(["platform", "failure_mode"]).agg(n=("execution_id", "size"),
                                                     **{f"detected_{m}": (f"detected_{m}", "mean") for m in ("M1", "M4", "M7")})
    t.reset_index().to_csv(out / "failure_modes.csv", index=False, float_format="%.6f")


def task_spec_table(config_dir: Path, out: Path, used: set[str] | None = None) -> dict:
    """Size of every task specification used by a task of the dataset (``used``: spec names)."""
    def numbers(node) -> int:
        if isinstance(node, bool):
            return 0
        if isinstance(node, (int, float)):
            return 1
        if isinstance(node, dict):
            return sum(numbers(v) for v in node.values())
        if isinstance(node, list):
            return sum(numbers(v) for v in node)
        return 0
    rows = []
    for f in sorted((config_dir / "tasks").glob("*.yaml")):
        spec = yaml.safe_load(f.read_text()) or {}
        if used is not None and f.stem not in used:
            continue
        body = spec
        events = body.get("phase_events") or {}
        phases = len(set(events.values())) + 1 if events else 0   # the initial phase and one per phase-starting event
        rows.append(dict(spec=f.stem, constants=numbers(body), phases=phases,
                         ordered="yes" if body.get("template") else "no"))
    t = pd.DataFrame(rows)
    t.to_csv(out / "task_spec_sizes.csv", index=False)
    lines = ["\\begin{tabular}{lccc}", "\\toprule",
             "\\textbf{Task specification} & \\textbf{Phases} & \\textbf{Ordered template} & \\textbf{Numeric constants} \\\\",
             "\\midrule"] + [f"{r.spec.replace('_', '\\_')} & {r.phases} & {r.ordered} & {r.constants} \\\\" for r in t.itertuples()]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "task_spec_table.tex").write_text("\n".join(lines) + "\n")
    return {"specs": int(len(t)), "constants_median": float(t["constants"].median()),
            "constants_min": int(t["constants"].min()), "constants_max": int(t["constants"].max())}


def timing(dataset: Dataset, config: dict, out: Path) -> dict:
    """One query execution per scenario: time to build its automaton and to compare it with the reference's."""
    factory, metric = AutomatonFactory(config), AutomataDistance(config)
    rows = []
    for (platform, task, scen), ex in sorted(dataset.scenarios().items()):
        ref = next(e for e in ex if e.is_reference)
        q = next(e for e in ex if not e.is_reference)
        rf, qf = ref.read(), q.read()
        a_ref = factory.build_execution(ref, ref, frame=rf, reference_frame=rf); t1 = time.perf_counter()
        a_q = factory.build_execution(q, ref, frame=qf, reference_frame=rf); t2 = time.perf_counter()
        metric.compare(a_ref, a_q); t3 = time.perf_counter()
        rows.append(dict(platform=platform, task=task, scenario=scen, samples=len(qf), build_s=t2 - t1, compare_s=t3 - t2))
    t = pd.DataFrame(rows)
    t.to_csv(out / "timing.csv", index=False, float_format="%.6f")
    return {"build_median_ms": float(1000 * t["build_s"].median()), "build_max_ms": float(1000 * t["build_s"].max()),
            "compare_median_ms": float(1000 * t["compare_s"].median()), "compare_max_ms": float(1000 * t["compare_s"].max()),
            "samples_median": float(t["samples"].median())}


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--skip-timing", action="store_true")
    args = p.parse_args()
    out = args.results / "protocol"
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    tau = config["evaluation"]["tau"]
    s = load_scores(args.results, tau)
    dataset = Dataset(args.dataset)
    checks: dict = {"fixed_tau": fixed_tau_table(s, out)}
    held = s[s["split"] == "held-out"].groupby(["platform", "task"])
    checks["bootstrap_heldout_per_task"] = {m: bootstrap(held[f"ok_{m}"].mean().to_numpy()) for m in METRICS}
    checks["same_sequence"] = same_sequence(s, tau, out)
    variation = success_variation(dataset, out)
    checks["success_variation"] = {"varied_tasks": [f"{a}/{b}" for a, b in variation[variation["varied"]][["platform", "task"]].itertuples(index=False)]}
    checks["varied_subset"] = varied_subset(args.results, variation, out)
    failure_modes(args.dataset, s, tau, out)
    used = {spec_key(config, platform, task) for platform, task, _ in dataset.scenarios()}
    checks["task_spec"] = task_spec_table(Path(args.config).parent if args.config else Path(__file__).resolve().parents[1] / "configs", out, used)
    if not args.skip_timing:
        checks["timing"] = timing(dataset, config, out)
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=float))
    print(json.dumps(checks, indent=1, default=float))


if __name__ == "__main__":
    main()
