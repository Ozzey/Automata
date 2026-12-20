from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from typing import Any, Mapping

from .config import deep_update

WEIGHT_TOL = 1.0e-6


def resolve_task_spec(config: Mapping[str, Any], task_type: str) -> dict[str, Any]:
    """Return the fixed task specification Theta_i for ``task_type``.

    ``tasks.default`` is merged with ``tasks.generic`` for unknown task types and
    with ``tasks.<task_type>`` otherwise. The result depends only on the config,
    never on a trajectory or a reference-query pair.
    """
    tasks = config.get("tasks", {}) or {}
    spec = deepcopy(tasks.get("default", {}) or {})
    key = task_type if task_type in tasks and task_type != "default" else "generic"
    deep_update(spec, deepcopy(tasks.get(key, {}) or {}))
    spec["task_type"] = task_type
    validate_task_spec(spec)
    return spec


def spec_key(config: Mapping[str, Any], platform: str | None, task: str) -> str:
    """Name of the task specification for a task on a platform.

    ``configs/tasks/<platform>__<task>.yaml`` (e.g. ``mujoco__reaching``) takes
    precedence over ``<task>.yaml`` because one task name can mean different
    robots and geometry on different platforms.
    """
    tasks = config.get("tasks", {}) or {}
    key = f"{platform}__{task}" if platform else task
    return key if key in tasks else task


def goal_source(spec: Mapping[str, Any]) -> str:
    """Where the goal p_g comes from: ``metadata`` (goal_* columns), ``reference_final``
    (the reference's final tracked position) or ``reference_final_object`` (the
    reference's final object position). The reference is the scenario's single
    successful execution, so this uses no outcome label."""
    return str((spec.get("goal") or {}).get("source", "metadata"))


def spec_digest(spec: Mapping[str, Any]) -> str:
    """Stable fingerprint of a task specification, stored in every automaton."""
    payload = {k: v for k, v in spec.items() if k != "task_type"}
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def phase_value(table: Mapping[str, Any], label: str) -> float:
    """Look up a per-phase constant, falling back to the ``default`` entry."""
    if label in table:
        return float(table[label])
    if "default" in table:
        return float(table["default"])
    raise KeyError(f"No value for phase '{label}' and no default in {dict(table)}")


def validate_task_spec(spec: Mapping[str, Any]) -> None:
    phase_events = spec.get("phase_events") or {}
    for name in spec.get("template") or []:
        _require(name in phase_events, f"template event '{name}' has no label in phase_events")
    _require(goal_source(spec) in ("metadata", "reference_final", "reference_final_object"),
             f"goal.source must be metadata, reference_final or reference_final_object, got '{goal_source(spec)}'")
    for name, pred in ((spec.get("events") or {}).get("predicates") or {}).items():
        _require("signal" in pred and "value" in pred, f"events.predicates.{name} needs 'signal' and 'value'")
        _require(str(pred.get("op", ">=")) in (">=", "<="), f"events.predicates.{name}.op must be '>=' or '<='")
        _require(str(pred.get("mode", "first")) in ("first", "every"), f"events.predicates.{name}.mode must be first or every")
    contact = (spec.get("signals") or {}).get("contact", "force")
    _require(contact in ("force", "tactile", "gripper"),
             f"signals.contact must be 'force', 'tactile' or 'gripper', got '{contact}'")
    if contact == "gripper":
        signals = spec.get("signals") or {}
        _require(bool(signals.get("gripper_columns")), "signals.gripper_columns must list the gripper_* columns of F")
        _require(signals.get("gripper_open") is not None, "signals.gripper_open (fully-open reading) is required")
    timing = spec.get("timing", {}) or {}
    for name, table in (("rho", timing.get("rho", {})), ("delta_min", timing.get("delta_min", {}))):
        if "default" not in (table or {}):
            raise ValueError(f"timing.{name} needs a 'default' entry")
    for label, value in (timing.get("rho") or {}).items():
        _require(float(value) >= 0.0, f"timing.rho[{label}] must be >= 0")
    for label, value in (timing.get("delta_min") or {}).items():
        _require(float(value) > 0.0, f"timing.delta_min[{label}] must be > 0 (avoids zero-width intervals)")
    for label, value in (timing.get("relevance") or {}).items():
        _require(0.0 <= float(value) <= 1.0, f"timing.relevance[{label}] must lie in [0, 1]")
    for key, value in (spec.get("feature_scales") or {}).items():
        _require(float(value) > 0.0, f"feature_scales[{key}] must be > 0")
    for key, value in (spec.get("feature_weights") or {}).items():
        _require(float(value) >= 0.0, f"feature_weights[{key}] must be >= 0")
    guard = spec.get("guard_signature") or {}
    for key, value in (guard.get("scales") or {}).items():
        _require(float(value) > 0.0, f"guard_signature.scales[{key}] must be > 0")
    for key, value in (guard.get("weights") or {}).items():
        _require(float(value) >= 0.0, f"guard_signature.weights[{key}] must be >= 0")
    for key in guard.get("relevant") or []:
        _require(key in (guard.get("scales") or {}), f"guard_signature.scales is missing relevant key '{key}'")


def validate_metric_config(metric_cfg: Mapping[str, Any]) -> None:
    """Check that every weight vector is nonnegative and sums to one.

    Together with bounded components this guarantees every distance lies in [0, 1].
    """
    groups = {
        "metric.state_weights": (metric_cfg.get("state_weights") or {}, ("label", "time", "feature")),
        "metric.global_weights": (metric_cfg.get("global_weights") or {}, ("state", "transition", "structure", "unmatched")),
        "metric.transition": (metric_cfg.get("transition") or {}, ("guard_weight", "reset_weight")),
    }
    for name, (table, keys) in groups.items():
        values = [float(table.get(k, float("nan"))) for k in keys]
        _require(all(not math.isnan(v) for v in values), f"{name} must define {', '.join(keys)}")
        _require(all(v >= 0.0 for v in values), f"{name} weights must be nonnegative")
        _require(abs(sum(values) - 1.0) <= WEIGHT_TOL, f"{name} weights must sum to 1 (got {sum(values):.6g})")
    for pair, value in (metric_cfg.get("label_similarity") or {}).items():
        _require(0.0 <= float(value) <= 1.0, f"metric.label_similarity[{pair}] must lie in [0, 1]")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)
