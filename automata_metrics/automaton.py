from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class DurationStats:
    mean: float
    std: float
    lower: float
    upper: float
    samples: int = 0

    def interval(self) -> tuple[float, float]:
        return float(self.lower), float(self.upper)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": float(self.mean),
            "std": float(self.std),
            "lower": float(self.lower),
            "upper": float(self.upper),
            "samples": int(self.samples),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DurationStats":
        return cls(
            mean=float(data.get("mean", 0.0)),
            std=float(data.get("std", 0.0)),
            lower=float(data.get("lower", data.get("mean", 0.0))),
            upper=float(data.get("upper", data.get("mean", 0.0))),
            samples=int(data.get("samples", 0)),
        )


@dataclass(slots=True)
class Guard:
    """Guard record G(e) = (I_source(e), psi(e), m^psi(e)).

    ``signature`` holds the measured transition evidence psi(e); its keys are
    the observed coordinates (the mask m^psi). ``thresholds`` keeps the
    detector settings epsilon^det for provenance only; no metric compares them.
    """

    event: str
    thresholds: dict[str, float] = field(default_factory=dict)
    clock_interval: tuple[float, float] | None = None
    expression: str | None = None
    signature: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event,
            "thresholds": {k: float(v) for k, v in self.thresholds.items()},
            "clock_interval": list(self.clock_interval) if self.clock_interval is not None else None,
            "expression": self.expression,
            "signature": {k: float(v) for k, v in self.signature.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Guard":
        if not data:
            return cls(event="phase_change")
        interval = data.get("clock_interval")
        return cls(
            event=str(data.get("event", "phase_change")),
            thresholds={str(k): float(v) for k, v in (data.get("thresholds") or {}).items()},
            clock_interval=(float(interval[0]), float(interval[1])) if interval is not None else None,
            expression=data.get("expression"),
            signature={str(k): float(v) for k, v in (data.get("signature") or {}).items()},
        )


@dataclass(slots=True)
class AutomatonState:
    id: str
    label: str
    duration: DurationStats
    features: dict[str, float]
    covariance: list[list[float]] | None = None
    support: int = 0
    order_mean: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def feature_vector(self, feature_names: list[str]) -> np.ndarray:
        return np.array([float(self.features.get(name, 0.0)) for name in feature_names], dtype=float)

    def covariance_matrix(self, feature_names: list[str]) -> np.ndarray | None:
        if self.covariance is None:
            return None
        cov = np.asarray(self.covariance, dtype=float)
        n = len(feature_names)
        if cov.shape != (n, n):
            return None
        return cov

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "duration": self.duration.to_dict(),
            "features": {k: float(v) for k, v in self.features.items()},
            "covariance": self.covariance,
            "support": int(self.support),
            "order_mean": float(self.order_mean),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AutomatonState":
        return cls(
            id=str(data["id"]),
            label=str(data["label"]),
            duration=DurationStats.from_dict(data.get("duration", {})),
            features={str(k): float(v) for k, v in (data.get("features") or {}).items()},
            covariance=data.get("covariance"),
            support=int(data.get("support", 0)),
            order_mean=float(data.get("order_mean", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class AutomatonTransition:
    source: str
    target: str
    event: str
    guard: Guard = field(default_factory=lambda: Guard(event="phase_change"))
    reset: list[str] = field(default_factory=lambda: ["c"])
    count: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "event": self.event,
            "guard": self.guard.to_dict(),
            "reset": list(self.reset),
            "count": int(self.count),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AutomatonTransition":
        return cls(
            source=str(data["source"]),
            target=str(data["target"]),
            event=str(data.get("event", "phase_change")),
            guard=Guard.from_dict(data.get("guard")),
            reset=list(data.get("reset") or ["c"]),
            count=int(data.get("count", 1)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class TimedAutomaton:
    name: str
    task_type: str
    states: dict[str, AutomatonState]
    transitions: list[AutomatonTransition]
    initial_state: str
    clocks: list[str]
    feature_names: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def state_list(self) -> list[AutomatonState]:
        return list(self.states.values())

    def outgoing(self, state_id: str) -> list[AutomatonTransition]:
        return [t for t in self.transitions if t.source == state_id]

    def incoming(self, state_id: str) -> list[AutomatonTransition]:
        return [t for t in self.transitions if t.target == state_id]

    def find_transition(self, source: str, target: str) -> AutomatonTransition | None:
        candidates = [t for t in self.transitions if t.source == source and t.target == target]
        if not candidates:
            return None
        return max(candidates, key=lambda t: t.count)

    def nominal_state_ids(self, max_steps: int | None = None) -> list[str]:
        """Return a representative state sequence.

        The data used here are mainly demonstrations with mostly sequential phases.
        We follow the most frequent outgoing transition from the initial state and
        stop on cycles; if that fails, states are returned by their mean order.
        """
        if not self.states:
            return []
        if self.initial_state not in self.states:
            return [s.id for s in sorted(self.states.values(), key=lambda x: x.order_mean)]
        max_steps = max_steps or max(1, len(self.states) + len(self.transitions) + 1)
        seq: list[str] = []
        seen: set[str] = set()
        current = self.initial_state
        for _ in range(max_steps):
            if current in seen or current not in self.states:
                break
            seq.append(current)
            seen.add(current)
            outgoing = [t for t in self.outgoing(current) if t.target not in seen]
            if not outgoing:
                break
            current = max(outgoing, key=lambda t: t.count).target
        if len(seq) < len(self.states):
            rest = [s.id for s in sorted(self.states.values(), key=lambda x: x.order_mean) if s.id not in seen]
            seq.extend(rest)
        return seq

    def nominal_labels(self) -> list[str]:
        return [self.states[state_id].label for state_id in self.nominal_state_ids() if state_id in self.states]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "task_type": self.task_type,
            "initial_state": self.initial_state,
            "clocks": list(self.clocks),
            "feature_names": list(self.feature_names),
            "states": [s.to_dict() for s in self.states.values()],
            "transitions": [t.to_dict() for t in self.transitions],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimedAutomaton":
        states = {str(s["id"]): AutomatonState.from_dict(s) for s in data.get("states", [])}
        transitions = [AutomatonTransition.from_dict(t) for t in data.get("transitions", [])]
        return cls(
            name=str(data.get("name", "automaton")),
            task_type=str(data.get("task_type", "unknown")),
            states=states,
            transitions=transitions,
            initial_state=str(data.get("initial_state", next(iter(states), ""))),
            clocks=list(data.get("clocks") or ["c"]),
            feature_names=list(data.get("feature_names") or []),
            metadata=dict(data.get("metadata") or {}),
        )
