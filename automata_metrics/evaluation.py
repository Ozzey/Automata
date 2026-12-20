"""Verification against one reference per scenario (paper Sec. III and VI).

Each execution is compared with the single successful reference of its
scenario; y_k = I[S_k >= tau]. Outcome labels are used only to score these
decisions and, for the optional M8, to fit weights on other scenarios.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .dataset import Dataset
from .distances import METRIC_KEYS, AutomataDistance
from .learned_weights import COMPONENTS, combine, learn_distance_weights, outcome_targets
from .serialization import load_automaton

ALL_METRICS = (*METRIC_KEYS, "M8")
COMPONENT_COLUMNS = ("c_state", "c_transition", "c_structure", "c_unmatched")


def score_executions(dataset: Dataset, automata_dir: str | Path, config: dict[str, Any], **filters: str) -> pd.DataFrame:
    """Distances d_M1..d_M7 and scores S_M1..S_M7 of every non-reference execution."""
    automata_dir = Path(automata_dir)
    metric = AutomataDistance(config)
    rows: list[dict[str, Any]] = []
    for (platform, task, scenario), executions in sorted(dataset.scenarios(**filters).items()):
        refs = [e for e in executions if e.is_reference]
        if len(refs) != 1:
            raise ValueError(f"scenario {(platform, task, scenario)} has {len(refs)} references")
        ref = refs[0]
        reference = load_automaton(automata_dir / f"{ref.execution_id}.automaton.json")
        for ex in executions:
            if ex.is_reference:
                continue
            query = load_automaton(automata_dir / f"{ex.execution_id}.automaton.json")
            result = metric.compare(reference, query)  # reference first: Theta_i of the reference task
            row: dict[str, Any] = {
                "execution_id": ex.execution_id,
                "reference_id": ref.execution_id,
                "platform": platform,
                "task": task,
                "scenario": scenario,
                "trial": ex.trial,
                "controller": ex.controller,
                "outcome": ex.outcome,
                "phases": " > ".join(query.nominal_labels()),
                "reference_phases": " > ".join(reference.nominal_labels()),
            }
            for key in METRIC_KEYS:
                row[f"d_{key}"] = result.metric_distances[key]
            row.update(dict(zip(COMPONENT_COLUMNS, (result.state_distance, result.transition_distance,
                                                    result.structural_distance, result.unmatched_penalty))))
            for key in METRIC_KEYS:
                row[f"S_{key}"] = result.metric_scores[key]
            rows.append(row)
    return pd.DataFrame(rows)


def add_learned_metric(scores: pd.DataFrame, beta: float = 1.0e-3, folds: int = 5) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Add d_M8/S_M8 with weights fit by cross-validation within each platform.

    Folds are the platform's (task, scenario) groups; with a single group the
    executions are split into ``folds`` contiguous folds. Each execution is
    scored with weights that never saw its label. Targets are y = 1 (success)
    and y = exp(-1), the attainable floor, for a failure (learned_weights).
    """
    scores = scores.copy()
    scores["d_M8"] = np.nan
    fits: list[dict[str, Any]] = []
    for platform, frame in scores.groupby("platform", sort=True):
        groups = frame[["task", "scenario"]].astype(str).agg("/".join, axis=1)
        if groups.nunique() >= 2:
            fold_of = groups
        else:
            order = np.argsort(frame["execution_id"].to_numpy())
            fold_ids = np.empty(len(frame), dtype=int)
            fold_ids[order] = np.arange(len(frame)) * min(folds, len(frame)) // len(frame)
            fold_of = pd.Series(fold_ids.astype(str), index=frame.index)
        for fold in sorted(fold_of.unique()):
            test = fold_of.index[fold_of == fold]
            train = fold_of.index[fold_of != fold]
            x = scores.loc[train, list(COMPONENT_COLUMNS)].to_numpy(float)
            y = outcome_targets(scores.loc[train, "outcome"] == "success")
            fit = learn_distance_weights(x, y, beta=beta)
            scores.loc[test, "d_M8"] = combine(scores.loc[test, list(COMPONENT_COLUMNS)].to_numpy(float), fit.vector())
            fits.append({"platform": platform, "held_out": str(fold), "n_train": int(len(train)),
                         "weights": fit.weights, "loss": fit.loss})
    scores["S_M8"] = np.exp(-scores["d_M8"])
    return scores, fits


def classification_table(scores: pd.DataFrame, thresholds: Iterable[float], by: str | list[str] = "platform") -> pd.DataFrame:
    """Accuracy, precision, recall, F1 and confusion counts per group, tau and metric."""
    rows = []
    metrics = [m for m in ALL_METRICS if f"S_{m}" in scores.columns]
    keys = [by] if isinstance(by, str) else list(by)
    for group, frame in scores.groupby(keys, sort=True):
        group_cols = dict(zip(keys, group if isinstance(group, tuple) else (group,)))
        for tau in thresholds:
            for m in metrics:
                applicable = frame[f"S_{m}"].notna().to_numpy()  # NaN: metric not applicable, not a decision
                positive = (frame["outcome"] == "success").to_numpy()[applicable]
                accept = (frame[f"S_{m}"].to_numpy(float)[applicable] >= float(tau))
                tp = int(np.sum(accept & positive)); fp = int(np.sum(accept & ~positive))
                fn = int(np.sum(~accept & positive)); tn = int(np.sum(~accept & ~positive))
                n = tp + tn + fp + fn
                rows.append({
                    **group_cols, "tau": float(tau), "metric": m,
                    "accuracy": (tp + tn) / n if n else np.nan,
                    "precision": tp / (tp + fp) if tp + fp else 0.0,
                    "recall": tp / (tp + fn) if tp + fn else 0.0,
                    "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
                    "TP": tp, "TN": tn, "FP": fp, "FN": fn, "N": n,
                })
    return pd.DataFrame(rows)


def task_overview(scores: pd.DataFrame, thresholds: Iterable[float], task_specs: Iterable[str]) -> pd.DataFrame:
    """One row per (platform, task): counts, phase-sequence variety, and per metric the
    ROC AUC of S_k (successes against failures) and the best accuracy over ``thresholds``."""
    specs = set(task_specs)
    thresholds = [float(t) for t in thresholds]
    metrics = [m for m in ALL_METRICS if f"S_{m}" in scores.columns]
    rows = []
    for (platform, task), frame in scores.groupby(["platform", "task"], sort=True):
        positive = (frame["outcome"] == "success").to_numpy()
        row: dict[str, Any] = {
            "platform": platform, "task": task,
            "task_spec": next((k for k in (f"{platform}__{task}", task) if k in specs), "generic (fallback)"),
            "scenarios": frame["scenario"].nunique(), "successes": int(positive.sum()), "failures": int((~positive).sum()),
            "distinct_phase_sequences": frame["phases"].nunique(),
            "reference_phases": " | ".join(sorted(frame["reference_phases"].unique())),
        }
        for m in metrics:
            score = frame[f"S_{m}"].to_numpy(float)
            applicable = ~np.isnan(score)
            row[f"{m}_applicable"] = int(applicable.sum())
            if not applicable.any():
                row[f"{m}_auc"] = row[f"{m}_best_acc"] = row[f"{m}_best_tau"] = np.nan
                continue
            score, pos = score[applicable], positive[applicable]
            accuracy = {t: float(np.mean((score >= t) == pos)) for t in thresholds}
            best = max(accuracy, key=accuracy.get)
            row[f"{m}_auc"] = _auc(score, pos)
            row[f"{m}_best_acc"] = accuracy[best]
            row[f"{m}_best_tau"] = best
        rows.append(row)
    return pd.DataFrame(rows)


def fixed_threshold_table(scores: pd.DataFrame, tau: Mapping[str, float], development_scenario: str = "s01") -> pd.DataFrame:
    """Decisions y_k = I[S_k >= tau_k] at the FIXED per-metric thresholds: accuracy,
    precision, recall, F1 and counts per (platform, task, metric), with the split
    (development / held-out / single-scenario) of each row."""
    scenarios = scores.groupby(["platform", "task"])["scenario"].transform("nunique")
    split = np.where(scenarios == 1, "single-scenario",
                     np.where(scores["scenario"].astype(str) == development_scenario, "development", "held-out"))
    frame_all = scores.assign(split=split)
    rows = []
    for name, part in [("all", frame_all), *frame_all.groupby("split", sort=True)]:
        for (platform, task), frame in part.groupby(["platform", "task"], sort=True):
            for m, t in tau.items():
                if f"S_{m}" not in frame.columns:
                    continue
                score = frame[f"S_{m}"].to_numpy(float)
                applicable = ~np.isnan(score)
                positive = (frame["outcome"] == "success").to_numpy()[applicable]
                accept = score[applicable] >= float(t)
                tp = int(np.sum(accept & positive)); fp = int(np.sum(accept & ~positive))
                fn = int(np.sum(~accept & positive)); tn = int(np.sum(~accept & ~positive))
                n = tp + tn + fp + fn
                rows.append({"split": name, "platform": platform, "task": task, "metric": m, "tau": float(t),
                             "accuracy": (tp + tn) / n if n else np.nan,
                             "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
                             "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0, "TP": tp, "TN": tn, "FP": fp, "FN": fn, "N": n})
    return pd.DataFrame(rows)


def split_overview(scores: pd.DataFrame, thresholds: Iterable[float], task_specs: Iterable[str],
                   development_scenario: str = "s01") -> pd.DataFrame:
    """task_overview separately for the development scenario (used to write the task
    specifications) and the held-out scenarios; tasks with a single scenario form
    their own split."""
    scenarios = scores.groupby(["platform", "task"])["scenario"].transform("nunique")
    split = np.where(scenarios == 1, "single-scenario",
                     np.where(scores["scenario"].astype(str) == development_scenario, "development", "held-out"))
    parts = [task_overview(frame, thresholds, task_specs).assign(split=name)
             for name, frame in scores.assign(split=split).groupby("split", sort=True)]
    return pd.concat(parts, ignore_index=True)


def _auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a success scores above a failure (ties count one half)."""
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def separation(scores: pd.DataFrame, keys: tuple[str, ...] = ("platform", "task", "scenario")) -> pd.DataFrame:
    """Score ranges of successes and failures and the margin (min success - max failure)."""
    rows = []
    metrics = [m for m in ALL_METRICS if f"S_{m}" in scores.columns]
    for group, frame in scores.groupby(list(keys), sort=True):
        ok, bad = frame[frame["outcome"] == "success"], frame[frame["outcome"] == "failure"]
        for m in metrics:
            row = dict(zip(keys, group if isinstance(group, tuple) else (group,)))
            s, f = ok[f"S_{m}"], bad[f"S_{m}"]
            row.update({"metric": m, "n_success": len(s), "n_failure": len(f),
                        "success_min": s.min(), "success_max": s.max(),
                        "failure_min": f.min(), "failure_max": f.max(),
                        "margin": (s.min() - f.max()) if len(s) and len(f) else np.nan})
            rows.append(row)
    return pd.DataFrame(rows)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
