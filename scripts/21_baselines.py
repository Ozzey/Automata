#!/usr/bin/env python3
"""Baselines against the timed-automata metrics on the same executions (paper Table 4).

Scores every execution with the baselines (six reported), which receive the recorded signals
and the scenario's single reference but not the task specification of the proposed metrics
(the supervised one also the labels of scenario s01), and evaluates them and the automata metrics on the same
executions (every execution except the reference), choosing one threshold per baseline
on s01 and applying it to s02/s03; see automata_metrics/baselines.py for the methods,
their sources and the protocol. Needs the `baselines` extra (pip install -e
'.[baselines]') and the scores of 11_score_executions.py.

Writes <out>/baseline_scores.csv     anomaly score of every test execution per method
                                     (auto_<M> = -S_M)
       <out>/baseline_per_task.csv   AUROC and accuracy per method and task
       <out>/baseline_summary.csv    mean per task, real robot and simulation apart
       <out>/baseline_table.tex      the paper's table (booktabs tabular)
Two runs give byte-identical files, whatever --jobs is.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from _common import add_filters, filters, parser

from automata_metrics.baselines import (BASE_SEED, add_automata_scores, configure_runtime, evaluate,
                                        latex_baseline_table, pca_svm_scores, prepare_scenario, score_scenario, summarize)
from automata_metrics.config import load_config
from automata_metrics.dataset import Dataset


def _score(job):
    executions, seed = job
    sc = prepare_scenario(executions)
    return sc, score_scenario(sc, seed)


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--results", required=True, type=Path, help="Results root with real/ and sim/ (scores.csv)")
    p.add_argument("--out", type=Path, default=None, help="Default: <results>/baselines")
    p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="Scenarios scored in parallel")
    p.add_argument("--seed", type=int, default=BASE_SEED, help="Base seed of the per-scenario seeds")
    add_filters(p)
    args = p.parse_args()
    out = args.out or (args.results / "baselines")
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    tau = config.get("evaluation", {}).get("tau", {})
    dev = config.get("evaluation", {}).get("development_scenario", "s01")
    configure_runtime()

    t0 = time.time()
    scenarios = Dataset(args.dataset).scenarios(**filters(args))
    jobs = [(scenarios[key], args.seed) for key in sorted(scenarios)]
    prepared, parts = {}, []
    with ProcessPoolExecutor(max_workers=max(1, args.jobs), initializer=configure_runtime) as pool:
        for sc, frame in pool.map(_score, jobs):
            prepared[sc.key] = sc
            parts.append(frame)
            print(f"{' '.join(sc.key)}: {len(frame)} test runs, {time.time() - t0:.0f} s", flush=True)
    scores = pd.concat(parts, ignore_index=True)
    scores.insert(len(scores.columns), "pca_svm", scores["execution_id"].map(pca_svm_scores(prepared, dev)))
    automata = pd.concat([pd.read_csv(args.results / g / "scores.csv", dtype={"scenario": str}) for g in ("real", "sim")
                          if (args.results / g / "scores.csv").exists()])
    scores = add_automata_scores(scores, automata, list(tau))
    scores.to_csv(out / "baseline_scores.csv", index=False)

    per_task = evaluate(scores, tau, dev)
    per_task.to_csv(out / "baseline_per_task.csv", index=False)
    summary = summarize(per_task)
    summary.to_csv(out / "baseline_summary.csv", index=False)
    (out / "baseline_table.tex").write_text(latex_baseline_table(summary))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False))
    print(f"{len(scores)} test executions, {scores.groupby(['platform', 'task']).ngroups} tasks, "
          f"{time.time() - t0:.0f} s: {out}")


if __name__ == "__main__":
    main()
