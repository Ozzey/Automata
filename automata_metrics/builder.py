from __future__ import annotations

from typing import Any, Mapping

from .automaton import AutomatonState, AutomatonTransition, DurationStats, Guard, TimedAutomaton
from .segmentation import Segment
from .task_spec import phase_value, resolve_task_spec, spec_digest


class AutomatonBuilder:
    """Construct an execution automaton A = B_i(xi) from exactly one trajectory.

    Paper Eq. (2): no mean, variance, covariance, or
    duration distribution is estimated from additional executions. Each phase
    becomes its own state, so repeated phases stay visible to M6.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.auto_cfg = config.get("automaton", {})
        self.feature_names = list(config.get("features", {}).get("state_feature_names", []))
        if not self.feature_names:
            raise ValueError("No state_feature_names configured.")

    def build(self, task_name: str, task_type: str, trajectories: list[list[Segment]]) -> TimedAutomaton:
        if len(trajectories) != 1:
            raise ValueError(
                f"{task_name}: an automaton is built from exactly one trajectory (single-reference setting); "
                f"got {len(trajectories)}"
            )
        segments = trajectories[0]
        if not segments:
            raise ValueError(f"No segments for task {task_name}")
        spec = resolve_task_spec(self.config, task_type)
        clock = str(self.auto_cfg.get("clock_name", "c"))

        states: dict[str, AutomatonState] = {}
        ids: list[str] = []
        seen: dict[str, int] = {}
        for seg in segments:
            seen[seg.label] = seen.get(seg.label, 0) + 1
            sid = seg.label if seen[seg.label] == 1 else f"{seg.label}_{seen[seg.label]}"
            ids.append(sid)
            states[sid] = AutomatonState(
                id=sid,
                label=seg.label,
                duration=self.duration_interval(seg.duration, seg.label, spec),
                features={k: float(v) for k, v in seg.features.items() if k in self.feature_names},
                covariance=None,
                support=1,
                order_mean=float(seg.order),
                metadata={
                    "start_time": seg.start_time,
                    "end_time": seg.end_time,
                    "entry_event": seg.entry_event,
                    "observed_features": sorted(k for k in seg.features if k in self.feature_names),
                },
            )

        transitions: list[AutomatonTransition] = []
        for (src_id, src), (dst_id, dst) in zip(zip(ids, segments), zip(ids[1:], segments[1:])):
            event = dst.entry_event or f"{src.label}_to_{dst.label}"
            interval = states[src_id].duration.interval()
            transitions.append(
                AutomatonTransition(
                    source=src_id,
                    target=dst_id,
                    event=event,
                    guard=Guard(
                        event=event,
                        thresholds=dict(dst.thresholds),
                        clock_interval=interval,
                        expression=f"{event} and {clock} in [{interval[0]:.6g}, {interval[1]:.6g}]",
                        signature=dict(dst.entry_signature),
                    ),
                    reset=[clock],
                    count=1,
                )
            )

        return TimedAutomaton(
            name=task_name,
            task_type=task_type,
            states=states,
            transitions=transitions,
            initial_state=ids[0],
            clocks=[clock],
            feature_names=self.feature_names,
            metadata={
                "num_trajectories": 1,
                "num_segments": len(segments),
                "source_files": sorted({seg.source_file for seg in segments}),
                "task_spec_digest": spec_digest(spec),
                "detector_thresholds": dict(segments[0].thresholds),
            },
        )

    @staticmethod
    def duration_interval(d_hat: float, label: str, spec: Mapping[str, Any]) -> DurationStats:
        """Paper Eq. (8) with fixed rho and delta_min."""
        timing = spec.get("timing", {}) or {}
        rho = phase_value(timing.get("rho", {}), label)
        delta_min = phase_value(timing.get("delta_min", {}), label)
        delta = max(delta_min, rho * float(d_hat))
        return DurationStats(
            mean=float(d_hat),
            std=0.0,
            lower=max(0.0, float(d_hat) - delta),
            upper=float(d_hat) + delta,
            samples=1,
        )
