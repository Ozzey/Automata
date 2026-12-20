from __future__ import annotations

import copy
import math
import random

import pytest

from automata_metrics.automaton import AutomatonState, AutomatonTransition, DurationStats, Guard, TimedAutomaton
from automata_metrics.builder import AutomatonBuilder
from automata_metrics.config import load_config
from automata_metrics.distances import METRIC_KEYS, AutomataDistance
from automata_metrics.task_spec import resolve_task_spec

FEATURES = ["mean_ee_speed", "mean_force", "max_force", "ee_displacement", "mean_torque", "torque_energy"]


def make_automaton(name, labels, features=None, durations=None, signatures=None, task="insertion"):
    cfg = load_config(None)
    spec = resolve_task_spec(cfg, task)
    states, transitions = {}, []
    for i, label in enumerate(labels):
        feats = (features or {}).get(i, {k: 1.0 for k in FEATURES})
        d = (durations or {}).get(i, 1.0)
        states[f"s{i}"] = AutomatonState(
            id=f"s{i}", label=label, duration=AutomatonBuilder.duration_interval(d, label, spec),
            features=dict(feats), support=1, order_mean=float(i),
        )
    for i in range(len(labels) - 1):
        event = f"{labels[i + 1]}_onset"
        transitions.append(
            AutomatonTransition(
                source=f"s{i}", target=f"s{i + 1}", event=event,
                guard=Guard(event=event, clock_interval=states[f"s{i}"].duration.interval(),
                            signature=dict((signatures or {}).get(i, {"force_norm": 5.0, "xy_speed": 0.01}))),
                reset=["c"],
            )
        )
    return TimedAutomaton(name=name, task_type=task, states=states, transitions=transitions,
                          initial_state="s0", clocks=["c"], feature_names=FEATURES)


LABELS = ["approach", "contact", "alignment", "insertion", "release"]


def test_identity_gives_zero_for_every_metric() -> None:
    metric = AutomataDistance(load_config(None))
    a = make_automaton("a", LABELS)
    result = metric.compare(a, a)
    assert all(math.isclose(v, 0.0, abs_tol=1e-12) for v in result.metric_distances.values())
    assert math.isclose(result.similarity, 1.0)


def test_scores_are_exp_minus_distance() -> None:
    metric = AutomataDistance(load_config(None))
    result = metric.compare(make_automaton("a", LABELS), make_automaton("b", LABELS[:3]))
    for key in METRIC_KEYS:
        assert math.isclose(result.metric_scores[key], math.exp(-result.metric_distances[key]))
    assert math.isclose(result.similarity, math.exp(-result.distance))


def test_all_distances_bounded_in_unit_interval() -> None:
    rng = random.Random(0)
    metric = AutomataDistance(load_config(None))
    pool = ["approach", "contact", "alignment", "insertion", "release", "sustained_sliding"]
    for trial in range(300):
        automata = []
        for side in range(2):
            n = rng.randint(1, 7)
            labels = [rng.choice(pool) for _ in range(n)]
            feats = {i: {k: rng.uniform(-1e4, 1e4) for k in FEATURES if rng.random() > 0.2} for i in range(n)}
            durs = {i: rng.uniform(0.0, 50.0) for i in range(n)}
            sigs = {i: {k: rng.uniform(-1e3, 1e3) for k in ["force_norm", "xy_speed", "z_displacement"] if rng.random() > 0.3} for i in range(n)}
            automata.append(make_automaton(f"t{trial}_{side}", labels, feats, durs, sigs))
        result = metric.compare(*automata)
        for key, value in result.metric_distances.items():
            if math.isnan(value):  # only M3 (no timed reference phase) and M5 (no transitions) may be not applicable
                assert key in ("M3", "M5"), (key, value)
            else:
                assert 0.0 <= value <= 1.0, (key, value)
        for value in (result.state_distance, result.transition_distance, result.structural_distance, result.unmatched_penalty):
            assert math.isnan(value) or 0.0 <= value <= 1.0


def test_feature_tolerance_is_fixed_not_estimated_from_the_pair() -> None:
    metric = AutomataDistance(load_config(None))
    a = make_automaton("a", LABELS[:4])
    b = make_automaton("b", LABELS[:4], features={1: {k: 3.0 for k in FEATURES}})
    # b2 and b3 add the same unmatched phase (it counts 1 in d_4); its magnitudes differ wildly.
    b2 = make_automaton("b2", LABELS[:4] + ["release"],
                        features={1: {k: 3.0 for k in FEATURES}, 4: {k: 1e6 for k in FEATURES}})
    b3 = make_automaton("b3", LABELS[:4] + ["release"],
                        features={1: {k: 3.0 for k in FEATURES}, 4: {k: 0.0 for k in FEATURES}})
    m4_b = metric.compare(a, b).metric_distances["M4"]
    m4_b2 = metric.compare(a, b2).metric_distances["M4"]
    m4_b3 = metric.compare(a, b3).metric_distances["M4"]
    assert m4_b > 0.0 and m4_b2 > m4_b
    assert math.isclose(m4_b2, m4_b3), "kappa^phi must not depend on the other states of the pair"


def test_m1_is_symbolic_only() -> None:
    metric = AutomataDistance(load_config(None))
    a = make_automaton("a", LABELS)
    b = make_automaton("b", LABELS, features={i: {k: 99.0 for k in FEATURES} for i in range(5)},
                       durations={i: 40.0 for i in range(5)})
    result = metric.compare(a, b)
    assert result.metric_distances["M1"] == 0.0
    assert result.metric_distances["M3"] > 0.0 and result.metric_distances["M4"] > 0.0


def test_m1_prefers_exact_label_matches_on_ties() -> None:
    metric = AutomataDistance(load_config(None))
    a = make_automaton("a", ["approach", "contact"])
    b = make_automaton("b", ["contact"])
    # Cost 1 either way (delete approach, or substitute approach->contact and delete contact);
    # the tie-break must keep the exact contact|contact match.
    result = metric.compare(a, b)
    assert result.matches == [("s1", "s0")]
    # M2 compares labels on the normalised clock: contact covers the second half
    # of a and all of b, so the labels differ during the first half.
    assert math.isclose(result.metric_distances["M2"], 0.5)


def test_m3_uses_timing_relevance_and_ignores_approach() -> None:
    metric = AutomataDistance(load_config(None))
    a = make_automaton("a", LABELS)
    b = make_automaton("b", LABELS, durations={0: 30.0})  # only the free-space approach differs
    assert metric.compare(a, b).metric_distances["M3"] == 0.0


def test_m5_ignores_detector_thresholds_and_clock_intervals() -> None:
    metric = AutomataDistance(load_config(None))
    a = make_automaton("a", LABELS)
    b = copy.deepcopy(a)
    for t in b.transitions:
        t.guard.thresholds = {"force_on": 123.0}
        t.guard.clock_interval = (50.0, 60.0)
    assert metric.compare(a, b).metric_distances["M5"] == 0.0
    c = make_automaton("c", LABELS, signatures={1: {"force_norm": 25.0, "xy_speed": 0.01}})
    assert metric.compare(a, c).metric_distances["M5"] > 0.0


def test_missing_modality_is_masked_not_zero() -> None:
    metric = AutomataDistance(load_config(None))
    no_torque = {i: {k: 1.0 for k in FEATURES if "torque" not in k} for i in range(5)}
    a = make_automaton("a", LABELS)
    b = make_automaton("b", LABELS, features=no_torque)
    assert metric.compare(a, b).metric_distances["M4"] == 0.0


def test_weights_must_sum_to_one() -> None:
    cfg = load_config(None)
    cfg["metric"]["global_weights"]["state"] = 0.9
    with pytest.raises(ValueError):
        AutomataDistance(cfg)


def test_builder_accepts_exactly_one_trajectory() -> None:
    builder = AutomatonBuilder(load_config(None))
    with pytest.raises(ValueError, match="exactly one trajectory"):
        builder.build("x", "insertion", [[], []])


def test_single_reference_timing_band() -> None:
    spec = resolve_task_spec(load_config(None), "insertion")
    short = AutomatonBuilder.duration_interval(0.1, "contact", spec)   # delta_min dominates
    long = AutomatonBuilder.duration_interval(10.0, "contact", spec)   # rho * d dominates
    assert (short.lower, short.upper) == pytest.approx((0.05, 0.15))
    assert (long.lower, long.upper) == pytest.approx((8.0, 12.0))


def test_fixed_threshold_table_uses_the_configured_tau() -> None:
    import pandas as pd
    from automata_metrics.evaluation import fixed_threshold_table
    scores = pd.DataFrame({
        "platform": ["sim"] * 4, "task": ["t"] * 4, "scenario": ["s01", "s01", "s02", "s02"],
        "outcome": ["success", "failure", "success", "failure"],
        "S_M7": [0.95, 0.75, 0.85, 0.70], "S_M3": [float("nan")] * 4,
    })
    table = fixed_threshold_table(scores, {"M7": 0.8, "M3": 0.7})
    m7 = table[table.metric == "M7"].set_index("split")
    assert m7.loc["all", "accuracy"] == 1.0 and m7.loc["development", "accuracy"] == 1.0 and m7.loc["held-out", "accuracy"] == 1.0
    assert (table[table.metric == "M3"]["N"] == 0).all()  # not applicable: no decisions
    assert fixed_threshold_table(scores, {"M7": 0.9})["accuracy"].iloc[0] == 0.75  # a different tau changes the decisions
