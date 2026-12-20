from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .alignment import AlignmentOp, normalized_edit_distance, sequence_alignment
from .automaton import AutomatonState, AutomatonTransition, Guard, TimedAutomaton
from .task_spec import phase_value, resolve_task_spec, spec_digest, validate_metric_config

METRIC_KEYS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")
_BOUND_TOL = 1.0e-9


@dataclass(slots=True)
class DistanceResult:
    """Distances d_1..d_7 of paper Sec. V, each in [0, 1] or NaN when not applicable.

    ``distance`` is the composite d_7 and ``similarity`` = exp(-d_7). The four
    composite components are kept under their historical names:
    state_distance = D_S, transition_distance = d_5, structural_distance = d_6,
    unmatched_penalty = d_U. A metric is not applicable (NaN) when its
    definition has nothing to compare: d_3 when the reference has no phase with
    timing relevance omega^t > 0, d_5 when neither automaton has a transition.
    The composite weights are then renormalised over the applicable terms.
    """

    distance: float
    similarity: float
    state_distance: float
    transition_distance: float
    structural_distance: float
    unmatched_penalty: float
    metric_distances: dict[str, float] = field(default_factory=dict)
    matches: list[tuple[str, str]] = field(default_factory=list)
    alignment: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def metric_scores(self) -> dict[str, float]:
        """S_k = exp(-d_k) (paper Eq. (4))."""
        return {key: math.exp(-value) for key, value in self.metric_distances.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance": float(self.distance),
            "similarity": float(self.similarity),
            "metrics": {k: float(v) for k, v in self.metric_distances.items()},
            "scores": {k: float(v) for k, v in self.metric_scores.items()},
            "components": {
                "state_distance": float(self.state_distance),
                "transition_distance": float(self.transition_distance),
                "structural_distance": float(self.structural_distance),
                "unmatched_penalty": float(self.unmatched_penalty),
            },
            "matches": [[a, b] for a, b in self.matches],
            "alignment": self.alignment,
            "metadata": self.metadata,
        }


class AutomataDistance:
    """Timed-automata distances M1-M7 exactly as defined in paper Sec. V.

    ``compare(a, b)`` evaluates d_k(A_i, A_j) with A_i = ``a``: the task
    specification Theta_i (tolerances kappa, timing relevance omega, guard
    scales) is that of ``a``'s task. For verification pass the reference first.
    Every tolerance is a fixed config constant; nothing is estimated from the pair.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.metric_cfg = config.get("metric", {})
        validate_metric_config(self.metric_cfg)
        self.eps = float(self.metric_cfg.get("epsilon", 1.0e-9))
        self.feature_names = list(config.get("features", {}).get("state_feature_names", []))

    # ------------------------------------------------------------------ main
    def compare(self, a: TimedAutomaton, b: TimedAutomaton) -> DistanceResult:
        spec = resolve_task_spec(self.config, a.task_type)
        self._check_specs(a, b)
        seq_a, seq_b = a.nominal_state_ids(), b.nominal_state_ids()
        ops = self._align(a, b, seq_a, seq_b)
        matches = [(op.left, op.right) for op in ops if op.left is not None and op.right is not None]

        d1 = float(sum(op.cost for op in ops) / max(len(seq_a), len(seq_b), 1))
        d2 = self.label_agreement_distance(a, b)
        d3 = self.timing_metric(a, b, matches, spec)
        d4 = self.feature_metric(a, b, matches, spec)
        d5 = self.transition_distance(a, b, matches, spec)
        d6 = self.structural_distance(a, b)
        du = self.unmatched_penalty(a, b, matches)

        alpha = self.metric_cfg["state_weights"]
        ds = self._weighted([(float(alpha["label"]), d2), (float(alpha["time"]), d3), (float(alpha["feature"]), d4)])
        lam = self.metric_cfg["global_weights"]
        d7 = self._weighted([
            (float(lam["state"]), ds),
            (float(lam["transition"]), d5),
            (float(lam["structure"]), d6),
            (float(lam["unmatched"]), du),
        ])
        metrics = {"M1": d1, "M2": d2, "M3": d3, "M4": d4, "M5": d5, "M6": d6, "M7": d7}
        for key, value in {**metrics, "D_S": ds, "d_U": du}.items():
            if not math.isnan(value) and not (-_BOUND_TOL <= value <= 1.0 + _BOUND_TOL):
                raise AssertionError(f"{key} = {value} left [0, 1]; check the configured weights")
        metrics = {k: (v if math.isnan(v) else min(1.0, max(0.0, v))) for k, v in metrics.items()}
        return DistanceResult(
            distance=metrics["M7"],
            similarity=math.exp(-metrics["M7"]),
            state_distance=ds,
            transition_distance=d5,
            structural_distance=d6,
            unmatched_penalty=du,
            metric_distances=metrics,
            matches=matches,
            alignment=[{"op": op.op, "left": op.left, "right": op.right, "cost": float(op.cost)} for op in ops],
            metadata={"task_spec": spec["task_type"], "task_spec_digest": spec_digest(spec)},
        )

    # -------------------------------------------------------------------- M1
    def correspondence_cost(self, left_label: str, right_label: str) -> float:
        """c_corr = 1 - sim_Sigma(labels); symbolic only (paper Eq. (13))."""
        if left_label == right_label:
            return 0.0
        table = self.metric_cfg.get("label_similarity", {}) or {}
        sim = table.get(f"{left_label}|{right_label}", table.get(f"{right_label}|{left_label}", 0.0))
        return 1.0 - float(sim)

    def _align(self, a: TimedAutomaton, b: TimedAutomaton, seq_a: list[str], seq_b: list[str]) -> list[AlignmentOp[str]]:
        return sequence_alignment(
            seq_a,
            seq_b,
            lambda x, y: self.correspondence_cost(a.states[x].label, b.states[y].label),
            insertion_cost=1.0,
            deletion_cost=1.0,
            exact_match=lambda x, y: a.states[x].label == b.states[y].label,
        )

    # -------------------------------------------------------------------- M2
    @staticmethod
    def label_distance(left_label: str, right_label: str) -> float:
        """d_label = I[L_i(s_a) != L_j(s_b)] (the 0/1 label similarity of paper Sec. V-A)."""
        return 0.0 if left_label == right_label else 1.0

    @staticmethod
    def label_agreement_distance(a: TimedAutomaton, b: TimedAutomaton) -> float:
        """d_2: fraction of normalised time in which the active phase labels differ.

        Each automaton's phase sequence is laid on its own clock normalised to
        [0, 1] (phase duration / total duration), so the pace of an execution
        does not matter, only which phase is active at the same fraction of the
        task. A missing, extra, repeated, or substituted phase shifts or changes
        the labels and raises d_2; the correspondence of M1 is not used.
        """
        def timeline(automaton: TimedAutomaton) -> list[tuple[float, str]]:
            ids = automaton.nominal_state_ids()
            durations = np.array([max(0.0, float(automaton.states[s].duration.mean)) for s in ids])
            if durations.sum() <= 0.0:
                durations = np.ones(len(ids))
            ends = np.cumsum(durations) / durations.sum()
            return [(float(e), automaton.states[s].label) for e, s in zip(ends, ids)]

        ta, tb = timeline(a), timeline(b)
        if not ta or not tb:
            return 1.0
        cuts = sorted({0.0, 1.0, *(e for e, _ in ta), *(e for e, _ in tb)})
        mismatch, ia, ib = 0.0, 0, 0
        for lo, hi in zip(cuts, cuts[1:]):
            while ia < len(ta) - 1 and ta[ia][0] <= lo:
                ia += 1
            while ib < len(tb) - 1 and tb[ib][0] <= lo:
                ib += 1
            if ta[ia][1] != tb[ib][1]:
                mismatch += hi - lo
        return float(min(1.0, max(0.0, mismatch)))

    # -------------------------------------------------------------------- M3
    def timing_distance(self, interval_a: tuple[float, float], interval_b: tuple[float, float]) -> float:
        """Interval IoU distance (paper Eq. (17))."""
        a0, a1 = sorted(map(float, interval_a))
        b0, b1 = sorted(map(float, interval_b))
        if abs(a0 - b0) <= self.eps and abs(a1 - b1) <= self.eps:
            return 0.0
        union = max(a1, b1) - min(a0, b0)
        if union <= self.eps:
            return 1.0
        inter = max(0.0, min(a1, b1) - max(a0, b0))
        return float(1.0 - inter / union)

    def timing_metric(self, a: TimedAutomaton, b: TimedAutomaton, matches: list[tuple[str, str]], spec: Mapping[str, Any]) -> float:
        """d_3 with timing-relevance weights omega_{i,s_a} (paper Eq. (19))."""
        relevance = (spec.get("timing", {}) or {}).get("relevance", {}) or {"default": 1.0}
        if not any(phase_value(relevance, state.label) > 0.0 for state in a.states.values()):
            return float("nan")  # the reference has no timed phase: M3 is not applicable
        weights = [phase_value(relevance, a.states[x].label) for x, _ in matches]
        total = float(sum(weights))
        if total <= 0.0:
            return 1.0  # no timed reference phase was matched
        values = [
            w * self.timing_distance(a.states[x].duration.interval(), b.states[y].duration.interval())
            for w, (x, y) in zip(weights, matches)
        ]
        return float(sum(values) / total)

    # -------------------------------------------------------------------- M4
    def feature_metric(self, a: TimedAutomaton, b: TimedAutomaton, matches: list[tuple[str, str]], spec: Mapping[str, Any]) -> float:
        """d_4: feature distance over matched states, with every unmatched state at
        the maximum 1 (as d_5 counts unmatched transitions): a phase that is
        missing or extra has no physical evidence that agrees with the reference."""
        values = [self.feature_distance(a.states[x], b.states[y], spec) for x, y in matches]
        unmatched = len(a.states) + len(b.states) - 2 * len(matches)
        values.extend([1.0] * unmatched)
        return self._mean(values)

    def feature_distance(self, sa: AutomatonState, sb: AutomatonState, spec: Mapping[str, Any]) -> float:
        """Bounded weighted feature distance (paper Eq. (21)).

        Only coordinates observed in both states are compared (m^Phi); each
        difference is divided by the fixed tolerance kappa^phi and clipped at 1.
        """
        scales = spec.get("feature_scales", {}) or {}
        weights = spec.get("feature_weights", {}) or {}
        shared = [r for r in self.feature_names if r in sa.features and r in sb.features]
        missing = [r for r in shared if r not in scales]
        if missing:
            raise ValueError(f"task '{spec['task_type']}' has no feature_scales (kappa^phi) for {missing}")
        num = den = 0.0
        for r in shared:
            w = float(weights.get(r, 1.0))
            delta = min(1.0, abs(float(sa.features[r]) - float(sb.features[r])) / float(scales[r]))
            num += w * delta * delta
            den += w
        if not shared or den <= 0.0:
            return 1.0
        return float(math.sqrt(num / den))

    # -------------------------------------------------------------------- M5
    def guard_distance(self, ga: Guard, gb: Guard, spec: Mapping[str, Any]) -> float:
        """Signature distance d_G (paper Eq. (24)).

        Compares measured transition evidence psi(e) on the task-relevant
        coordinates R^G_i with fixed scales kappa^G. Detector thresholds and
        clock intervals are not compared.
        """
        guard_cfg = spec.get("guard_signature", {}) or {}
        relevant = list(guard_cfg.get("relevant") or [])
        scales = guard_cfg.get("scales", {}) or {}
        weights = guard_cfg.get("weights", {}) or {}
        psi_a = {k: v for k, v in ga.signature.items() if k in relevant}
        psi_b = {k: v for k, v in gb.signature.items() if k in relevant}
        if not psi_a and not psi_b:
            return 0.0
        shared = [k for k in relevant if k in psi_a and k in psi_b]
        if not shared:
            # One signature empty, or disjoint observed coordinates: maximal distance.
            return 1.0
        num = den = 0.0
        for k in shared:
            w = float(weights.get(k, 1.0))
            num += w * min(1.0, abs(float(psi_a[k]) - float(psi_b[k])) / float(scales[k]))
            den += w
        return float(num / den) if den > 0.0 else 1.0

    @staticmethod
    def reset_distance(ta: AutomatonTransition, tb: AutomatonTransition) -> float:
        ra, rb = set(ta.reset or []), set(tb.reset or [])
        if not ra and not rb:
            return 0.0
        return float(1.0 - len(ra & rb) / len(ra | rb))

    def transition_pair_distance(self, ta: AutomatonTransition, tb: AutomatonTransition, spec: Mapping[str, Any]) -> float:
        """d_trans (paper Eq. (25))."""
        if ta.event != tb.event:
            return 1.0
        beta = self.metric_cfg["transition"]
        return float(
            float(beta["guard_weight"]) * self.guard_distance(ta.guard, tb.guard, spec)
            + float(beta["reset_weight"]) * self.reset_distance(ta, tb)
        )

    def transition_distance(self, a: TimedAutomaton, b: TimedAutomaton, matches: list[tuple[str, str]], spec: Mapping[str, Any]) -> float:
        """d_5 over transition pairs induced by M* plus unit-cost unmatched transitions (paper Eq. (26))."""
        if not a.transitions and not b.transitions:
            return float("nan")  # nothing to compare: M5 is not applicable
        map_ab = dict(matches)
        map_ba = {y: x for x, y in matches}
        pair_costs: list[float] = []
        unmatched = 0
        paired_b: set[tuple[str, str]] = set()
        for ta in a.transitions:
            tb = None
            if ta.source in map_ab and ta.target in map_ab:
                tb = b.find_transition(map_ab[ta.source], map_ab[ta.target])
            if tb is None:
                unmatched += 1
                continue
            pair_costs.append(self.transition_pair_distance(ta, tb, spec))
            paired_b.add((tb.source, tb.target))
        for tb in b.transitions:
            if (tb.source, tb.target) in paired_b:
                continue
            ta = None
            if tb.source in map_ba and tb.target in map_ba:
                ta = a.find_transition(map_ba[tb.source], map_ba[tb.target])
            if ta is None:
                unmatched += 1
        total = len(pair_costs) + unmatched
        return float((sum(pair_costs) + unmatched) / total) if total else 0.0

    # -------------------------------------------------------------------- M6
    @staticmethod
    def structural_distance(a: TimedAutomaton, b: TimedAutomaton) -> float:
        """Normalized unit-cost edit distance of phase-label sequences (paper Eq. (27))."""
        return normalized_edit_distance(a.nominal_labels(), b.nominal_labels())

    # ------------------------------------------------------------------- d_U
    @staticmethod
    def unmatched_penalty(a: TimedAutomaton, b: TimedAutomaton, matches: list[tuple[str, str]]) -> float:
        """Unmatched-state fraction (paper Eq. (29))."""
        total = len(a.states) + len(b.states)
        return float((total - 2 * len(matches)) / max(total, 1))

    # ----------------------------------------------------------------- utils
    @staticmethod
    def _mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else 1.0

    @staticmethod
    def _weighted(terms: list[tuple[float, float]]) -> float:
        """Weighted mean renormalised over the applicable (non-NaN) terms."""
        applicable = [(w, v) for w, v in terms if not math.isnan(v)]
        total = sum(w for w, _ in applicable)
        if total <= 0.0:
            return float("nan")
        return float(sum(w * v for w, v in applicable) / total)

    @staticmethod
    def _check_specs(a: TimedAutomaton, b: TimedAutomaton) -> None:
        da, db = a.metadata.get("task_spec_digest"), b.metadata.get("task_spec_digest")
        if a.task_type == b.task_type and da and db and da != db:
            warnings.warn(
                f"{a.name} and {b.name} were built with different task specifications ({da} vs {db}); "
                "rebuild both with the same fixed tolerances",
                stacklevel=3,
            )
