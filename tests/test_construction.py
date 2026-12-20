"""End-to-end checks of automaton construction on synthetic Franka-style CSVs."""
from __future__ import annotations


import numpy as np
import pytest
import pandas as pd

from automata_metrics.builder import AutomatonBuilder
from automata_metrics.config import load_config
from automata_metrics.distances import AutomataDistance
from automata_metrics.events import EventDetector
from automata_metrics.preprocessing import TrajectoryPreprocessor
from automata_metrics.segmentation import TrajectorySegmenter
from automata_metrics.pipeline import AutomatonFactory
from automata_metrics.task_spec import resolve_task_spec, spec_key

POS = ["pos_x", "pos_y", "pos_z"]
WRENCH = ["force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z"]


def insertion_df(depth=0.03, push=10.0, release=True, torque=True, speed_scale=1.0, seed=0) -> pd.DataFrame:
    """Canonical-format insertion execution: approach -> contact -> alignment (still) -> insertion -> release."""
    rng = np.random.default_rng(seed)
    dt = 0.01
    segs = [  # (duration, dz per s, force)
        (1.0 / speed_scale, -0.10 * speed_scale, 0.0),   # approach
        (0.3, 0.0, push),                                # contact, slight settle
        (0.5, 0.0, push),                                # alignment: in contact, still
        (1.0, -depth, push),                             # insertion
    ]
    if release:
        segs.append((0.6, 0.05, 0.0))                    # release / retract
    t, z, f = [0.0], [0.30], [0.0]
    for dur, vz, force in segs:
        for _ in range(int(round(dur / dt))):
            t.append(t[-1] + dt)
            z.append(z[-1] + vz * dt)
            f.append(force)
    t, z, f = np.array(t), np.array(z), np.array(f)
    df = pd.DataFrame({"time": t, POS[0]: 0.4 + 0 * t, POS[1]: 0.0 * t, POS[2]: z})
    df[WRENCH[0]] = 0.0
    df[WRENCH[1]] = 0.0
    df[WRENCH[2]] = f + rng.normal(0, 0.05, len(t))
    if torque:
        for col in WRENCH[3:]:
            df[col] = 0.1 * f / max(push, 1e-9)
    return df


def build(df: pd.DataFrame, name: str, cfg=None):
    cfg = cfg or load_config(None)
    spec = resolve_task_spec(cfg, "insertion")
    pre = TrajectoryPreprocessor(cfg)
    traj = pre.from_dataframe(df, name, "insertion")
    feats = pre.compute_features(traj)
    events = EventDetector(cfg).detect(traj, feats, spec)
    segments = TrajectorySegmenter(cfg).segment(traj, feats, events, spec)
    return AutomatonBuilder(cfg).build(name, "insertion", [segments]), events


def labels(automaton):
    return automaton.nominal_labels()


def test_successful_insertion_has_nominal_phases() -> None:
    ref, _ = build(insertion_df(), "ref")
    assert labels(ref) == ["approach", "contact", "alignment", "insertion", "release"]
    for state in ref.states.values():
        assert "duration" not in state.features
        lo, hi = state.duration.interval()
        assert hi - lo > 0.0


def test_failed_insertion_does_not_fabricate_phases() -> None:
    # Stops before insertion depth is reached and never releases.
    fail, _ = build(insertion_df(depth=0.005, release=False), "fail")
    assert "insertion" not in labels(fail)
    assert "release" not in labels(fail)


def test_thresholds_are_identical_for_every_trajectory() -> None:
    _, ev_ref = build(insertion_df(push=10.0), "ref")
    _, ev_q = build(insertion_df(push=30.0, speed_scale=2.0, seed=3), "q")
    assert ev_ref.thresholds == ev_q.thresholds


def test_missing_torque_is_masked() -> None:
    a, _ = build(insertion_df(torque=False), "no_torque")
    for state in a.states.values():
        assert "mean_torque" not in state.features and "torque_energy" not in state.features
    for t in a.transitions:
        assert "moment_norm" not in t.guard.signature


def test_failure_scores_lower_than_success() -> None:
    metric = AutomataDistance(load_config(None))
    ref, _ = build(insertion_df(seed=0), "ref")
    ok, _ = build(insertion_df(seed=1), "ok")
    fail, _ = build(insertion_df(depth=0.005, release=False, seed=2), "fail")
    weak, _ = build(insertion_df(push=3.5, seed=4), "weak_push")
    d_ok = metric.compare(ref, ok).metric_distances
    d_fail = metric.compare(ref, fail).metric_distances
    d_weak = metric.compare(ref, weak).metric_distances
    assert d_ok["M7"] < d_fail["M7"]
    assert d_ok["M4"] < d_weak["M4"]
    for d in (d_ok, d_fail, d_weak):
        assert all(0.0 <= v <= 1.0 for v in d.values())


def test_tare_removes_rest_offset_only() -> None:
    cfg = load_config(None)
    cfg["tasks"]["insertion"]["signals"] = {"contact": "force", "tare_until_motion": False, "tare_duration": 0.5}
    df = insertion_df()
    df[WRENCH[2]] += 25.0  # constant sensor offset
    pre = TrajectoryPreprocessor(cfg)
    traj = pre.from_dataframe(df, "offset", "insertion")
    assert abs(float(traj.force[:10, 2].mean())) < 0.5
    assert float(traj.force[:, 2].max()) > 9.0  # amplitude is not rescaled


def test_tare_window_ends_at_motion_onset() -> None:
    cfg = load_config(None)
    df = insertion_df()
    df[WRENCH[2]] += 25.0  # constant sensor offset
    rest = pd.DataFrame({c: [df[c].iloc[0]] * 50 for c in df.columns})
    rest["time"] = -np.arange(50, 0, -1) * 0.01  # 0.5 s at rest before the motion starts
    df = pd.concat([rest, df], ignore_index=True)
    traj = TrajectoryPreprocessor(cfg).from_dataframe(df, "rest_then_move", "insertion")
    assert 0.4 <= traj.metadata["tare_window_s"] <= 0.6
    assert abs(float(np.median(traj.force[:40, 2]))) < 0.5
    assert float(traj.force[:, 2].max()) > 9.0  # amplitude is not rescaled


def test_ordered_template_never_fabricates_later_phases() -> None:
    cfg = load_config(None)
    cfg["tasks"]["insertion"]["template"] = ["contact_onset", "alignment_onset", "insertion_onset", "contact_release"]
    full, _ = build(insertion_df(), "full", cfg)
    stopped, _ = build(insertion_df(depth=0.005, release=False), "stopped", cfg)
    assert labels(full) == ["approach", "contact", "alignment", "insertion", "release"]
    assert labels(stopped) == ["approach", "contact", "alignment"]


def test_contact_height_gate() -> None:
    cfg = load_config(None)
    cfg["tasks"]["default"]["events"]["contact"]["max_height"] = 0.10  # below the whole motion
    gated, events = build(insertion_df(), "gated", cfg)
    assert labels(gated) == ["approach"]
    assert events.thresholds["contact_max_height"] == 0.10


def gripper_df(retry: bool = False) -> pd.DataFrame:
    """G1-style insertion without force sensing: the gripper closes on the leg, the hand pushes 2 cm down."""
    t = np.arange(0.0, 6.0, 1.0 / 30.0)
    z = np.where(t < 2.0, 0.15, np.maximum(0.13, 0.15 - 0.02 * (t - 2.0)))
    grip = np.where(t < 1.0, 4.0, 0.2)                 # Dex1 reading: open 4.0, holding 0.2
    if retry:
        z = np.where((t >= 3.0) & (t < 4.5), 0.18, z)  # pull the leg back out ...
        grip = np.where((t >= 3.0) & (t < 4.0), 3.5, grip)  # ... with an open gripper, then grasp again
    return pd.DataFrame({"time": t, "pos_x": 0.3 + 0 * t, "pos_y": 0.15 + 0 * t, "pos_z": z,
                         "gripper_left": grip, "gripper_right": 2.2 + 0 * t})


GRIPPER_SPEC = {  # a two-finger gripper task without force sensing: closure stands in for F
    "initial_label": "approach",
    "signals": {"contact": "gripper", "gripper_columns": ["gripper_left"], "gripper_open": 5.5},
    "phase_events": {"contact_onset": "grasp", "insertion_onset": "insert", "contact_release": "release"},
    "events": {"contact": {"force_on": 4.5, "hysteresis_ratio": 0.8, "min_duration": 0.2, "fill_gap_duration": 0.1},
               "insertion": {"min_depth": 0.01}},
    "feature_scales": {"mean_force": 0.5, "max_force": 0.5},
    "guard_signature": {"relevant": ["force_norm"], "scales": {"force_norm": 0.5}},
}


def gripper_config():
    cfg = load_config(None)
    cfg["tasks"]["gripper_insertion"] = GRIPPER_SPEC
    return cfg


def build_g1(df: pd.DataFrame, name: str):
    cfg = gripper_config()
    spec = resolve_task_spec(cfg, "gripper_insertion")
    pre = TrajectoryPreprocessor(cfg)
    traj = pre.from_dataframe(df, name, "gripper_insertion", spec=spec)
    feats = pre.compute_features(traj)
    events = EventDetector(cfg).detect(traj, feats, spec)
    segments = TrajectorySegmenter(cfg).segment(traj, feats, events, spec)
    return AutomatonBuilder(cfg).build(name, "gripper_insertion", [segments]), traj


def test_gripper_closure_is_the_contact_signal() -> None:
    ok, traj = build_g1(gripper_df(), "ok")
    assert labels(ok) == ["approach", "grasp", "insert"]
    assert traj.has("force") and traj.metadata["contact_columns"] == ["gripper_left"]
    assert float(traj.force.max()) == pytest.approx(5.3)  # closure = 5.5 - 0.2, not rescaled
    retry, _ = build_g1(gripper_df(retry=True), "retry")
    assert labels(retry) == ["approach", "grasp", "insert", "release", "grasp"]
    d = AutomataDistance(gripper_config()).compare(ok, retry).metric_distances
    assert d["M6"] > 0.0 and all(0.0 <= v <= 1.0 for v in d.values() if not np.isnan(v))


def test_gripper_contact_needs_columns_and_open_reading() -> None:
    cfg = gripper_config()
    cfg["tasks"]["gripper_insertion"]["signals"] = {"contact": "gripper", "gripper_open": 5.5}
    with pytest.raises(ValueError, match="gripper_columns"):
        resolve_task_spec(cfg, "gripper_insertion")


def test_predicate_events_define_phases_from_any_signal() -> None:
    """A goal-reached phase from a goal-distance predicate; absent when the goal is never reached."""
    cfg = load_config(None)
    cfg["tasks"]["nav_test"] = {
        "initial_label": "idle",
        "template": ["moving", "arrived"],
        "phase_events": {"moving": "transit", "arrived": "at_goal"},
        "events": {"predicates": {
            "moving": {"signal": "ee_speed", "op": ">=", "value": 0.1, "min_duration": 0.2},
            "arrived": {"signal": "goal_distance", "op": "<=", "value": 0.2, "min_duration": 0.5},
        }},
    }
    t = np.arange(0.0, 12.0, 0.05)
    x = np.clip((t - 1.0) * 0.5, 0.0, 4.0)  # starts at 1 s, reaches x = 4 m at 9 s, then stops
    df = pd.DataFrame({"time": t, "pos_x": x, "pos_y": 0.0 * t, "pos_z": 0.0 * t})
    factory = AutomatonFactory(cfg)
    reached = factory.build(df, "reached", "nav_test", goal=(4.0, 0.0, 0.0))
    short = factory.build(df.assign(pos_x=np.minimum(x, 2.0)), "short", "nav_test", goal=(4.0, 0.0, 0.0))
    assert labels(reached) == ["idle", "transit", "at_goal"]
    assert labels(short) == ["idle", "transit"]
    d = AutomataDistance(cfg).compare(reached, short).metric_distances
    assert d["M6"] > 0.0 and d["M2"] > 0.0 and d["M4"] > 0.0


def test_platform_specific_spec_takes_precedence() -> None:
    cfg = load_config(None)
    cfg["tasks"]["mujoco__insertion"] = {"initial_label": "idle"}
    assert spec_key(cfg, "mujoco", "insertion") == "mujoco__insertion"
    assert spec_key(cfg, "no_such_platform", "insertion") == "insertion"
    assert spec_key(cfg, "real", "unknown_task") == "unknown_task"
