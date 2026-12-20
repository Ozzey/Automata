from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .events import EventResult
from .preprocessing import FORCE, OBJECT, ORIENTATION, TORQUE, FeatureSignal, Trajectory

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


@dataclass(slots=True)
class Segment:
    label: str
    start_idx: int
    end_idx: int
    start_time: float
    end_time: float
    duration: float
    # Observed phase features only; an unobserved modality is absent (m^Phi).
    features: dict[str, float]
    order: int
    source_file: str
    entry_event: str | None = None
    exit_event: str | None = None
    # psi(e) measured at the event that starts this phase; absent keys are unobserved (m^psi).
    entry_signature: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class TrajectorySegmenter:
    """Divide a trajectory at detected events into labelled phases.

    A phase is instantiated only when the event that starts it is observed
    (paper Sec. IV-A): nothing is placed at a fixed time fraction and no
    nominal phase is forced into an execution that did not show it. Events are
    taken in time order, so missing, repeated, or reordered phases are kept.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config

    def segment(
        self,
        trajectory: Trajectory,
        features: FeatureSignal,
        events: EventResult,
        spec: Mapping[str, Any],
    ) -> list[Segment]:
        n = trajectory.n_samples
        if n == 0:
            return []
        phase_events: Mapping[str, str] = spec.get("phase_events") or {}
        template = list(spec.get("template") or [])
        if template:
            # Ordered task template: each phase starts at the first occurrence of
            # its event after the previous phase began. A missing event ends the
            # sequence; later phases are not fabricated.
            boundaries = []
            last = -1
            for name in template:
                idx = next((e.index for e in sorted(events.events, key=lambda e: e.index)
                            if e.name == name and e.index > last), None)
                if idx is None:
                    break
                boundaries.append((idx, name))
                last = idx
        else:
            boundaries = sorted(
                ((e.index, e.name) for e in events.events if e.name in phase_events),
                key=lambda item: item[0],
            )
        # Several events at one sample: the last one starts the phase.
        starts: dict[int, str] = {}
        for idx, name in boundaries:
            starts[int(idx)] = name
        specs: list[tuple[int, str, str | None]] = []
        if 0 not in starts:
            specs.append((0, str(spec.get("initial_label", "approach")), None))
        specs.extend((idx, phase_events[name], name) for idx, name in sorted(starts.items()))

        segments: list[Segment] = []
        for k, (start, label, entry_event) in enumerate(specs):
            next_start = specs[k + 1][0] if k + 1 < len(specs) else None
            end = (next_start - 1) if next_start is not None else n - 1
            if end < start:
                continue
            exit_idx = next_start if next_start is not None else n - 1
            exit_event = specs[k + 1][2] if k + 1 < len(specs) else None
            segments.append(
                Segment(
                    label=label,
                    start_idx=int(start),
                    end_idx=int(end),
                    start_time=float(trajectory.time[start]),
                    end_time=float(trajectory.time[exit_idx]),
                    duration=max(0.0, float(trajectory.time[exit_idx] - trajectory.time[start])),
                    features=self._phase_features(trajectory, features, start, end, exit_idx),
                    order=len(segments),
                    source_file=trajectory.name,
                    entry_event=entry_event,
                    exit_event=exit_event,
                    entry_signature=self._signature(trajectory, features, start) if entry_event else {},
                    thresholds=dict(events.thresholds),
                    metadata={"n_samples": int(end - start + 1)},
                )
            )
        return segments

    def _phase_features(
        self, trajectory: Trajectory, features: FeatureSignal, start: int, end: int, exit_idx: int
    ) -> dict[str, float]:
        """Paper Eq. (9).

        Integrals use [t_enter, t_exit] so phase durations tile the execution;
        the peak force uses only the phase's own samples [start, end].
        """
        sl = slice(start, exit_idx + 1)
        own = slice(start, end + 1)
        time = trajectory.time[sl]
        duration = float(time[-1] - time[0]) if len(time) > 1 else 0.0

        def time_mean(signal: np.ndarray) -> float:
            values = signal[sl]
            if duration <= 0.0:
                return float(values[0])
            return float(_trapezoid(values, time) / duration)

        pos = trajectory.ee_position
        out: dict[str, float] = {
            "mean_ee_speed": time_mean(features["ee_speed"]),
            "ee_displacement": float(np.linalg.norm(pos[exit_idx] - pos[start])),
            # Pose at the phase exit: compared between matched phases, this is the
            # phase's end pose relative to the reference's end pose.
            "exit_x": float(pos[exit_idx, 0]),
            "exit_y": float(pos[exit_idx, 1]),
            "exit_z": float(pos[exit_idx, 2]),
        }
        if trajectory.has(ORIENTATION):
            out["max_tilt"] = float(np.max(features["tilt"][own]))
        if trajectory.has(FORCE):
            out["mean_force"] = time_mean(features["force_mag"])
            out["max_force"] = float(np.max(features["force_mag"][own]))
        if trajectory.has(TORQUE):
            torque = features["torque_mag"]
            out["mean_torque"] = time_mean(torque)
            out["torque_energy"] = float(_trapezoid(torque[sl] ** 2, time)) if duration > 0.0 else 0.0
        if trajectory.has(OBJECT):
            obj = trajectory.object_position
            out["object_displacement"] = float(np.linalg.norm(obj[exit_idx] - obj[start]))
            out["object_exit_x"] = float(obj[exit_idx, 0])
            out["object_exit_y"] = float(obj[exit_idx, 1])
            out["object_exit_z"] = float(obj[exit_idx, 2])
        return out

    def _signature(self, trajectory: Trajectory, features: FeatureSignal, idx: int) -> dict[str, float]:
        """Paper Eq. (12) psi(e) at the event sample."""
        out: dict[str, float] = {
            "xy_speed": float(features["xy_speed"][idx]),
            # d_z: vertical end-effector displacement from the start of the execution.
            "z_displacement": float(features["z_delta_from_start"][idx]),
        }
        if "force_mag" in features:
            out["force_norm"] = float(features["force_mag"][idx])
        if "torque_mag" in features:
            out["moment_norm"] = float(features["torque_mag"][idx])
        if "object_goal_distance" in features:
            out["object_goal_distance"] = float(features["object_goal_distance"][idx])
        if "goal_distance" in features:
            out["goal_distance"] = float(features["goal_distance"][idx])
        return out
