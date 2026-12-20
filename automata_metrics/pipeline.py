"""Execution -> timed automaton (paper Sec. IV), one execution at a time."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .automaton import TimedAutomaton
from .builder import AutomatonBuilder
from .dataset import Dataset, Execution
from .events import EventDetector
from .preprocessing import TrajectoryPreprocessor
from .segmentation import TrajectorySegmenter
from .serialization import save_automaton
from .task_spec import goal_source, resolve_task_spec, spec_key


class AutomatonFactory:
    """Build A = B_i(xi) for one trajectory with the fixed task specification."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.preprocessor = TrajectoryPreprocessor(config)
        self.detector = EventDetector(config)
        self.segmenter = TrajectorySegmenter(config)
        self.builder = AutomatonBuilder(config)

    def build(
        self,
        df: pd.DataFrame,
        name: str,
        task: str,
        goal: tuple[float, float, float] | None = None,
        platform: str | None = None,
    ) -> TimedAutomaton:
        key = spec_key(self.config, platform, task)
        spec = resolve_task_spec(self.config, key)
        trajectory = self.preprocessor.from_dataframe(df, name, key, spec=spec, goal=goal)
        features = self.preprocessor.compute_features(trajectory)
        events = self.detector.detect(trajectory, features, spec)
        segments = self.segmenter.segment(trajectory, features, events, spec)
        automaton = self.builder.build(task_name=name, task_type=key, trajectories=[segments])
        automaton.metadata["modalities"] = sorted(trajectory.modalities)
        automaton.metadata["contact_signal"] = trajectory.metadata["contact_signal"]
        return automaton

    def goal_for(self, execution: Execution, reference: Execution | None,
                 reference_frame: pd.DataFrame | None = None) -> tuple[float, float, float] | None:
        """Goal p_g of the execution's scenario, as the task specification says (task_spec.goal_source).

        ``reference_frame`` can replace the reference's stored samples (e.g. a
        perturbed copy in the noise experiment)."""
        spec = resolve_task_spec(self.config, spec_key(self.config, execution.platform, execution.task))
        source = goal_source(spec)
        if source == "metadata":
            return execution.goal
        if reference is None and reference_frame is None:
            raise ValueError(f"{execution.execution_id}: goal.source={source} needs the scenario reference")
        frame = reference_frame if reference_frame is not None else reference.read()
        last = frame.sort_values("time").iloc[-1]
        cols = ("pos_x", "pos_y", "pos_z") if source == "reference_final" else ("object_pos_x", "object_pos_y", "object_pos_z")
        if not all(c in last.index and pd.notna(last[c]) for c in cols):
            return None  # the reference does not observe this goal: the modality stays absent
        return tuple(float(last[c]) for c in cols)

    def build_execution(self, execution: Execution, reference: Execution | None = None,
                        frame: pd.DataFrame | None = None, reference_frame: pd.DataFrame | None = None) -> TimedAutomaton:
        goal = self.goal_for(execution, reference, reference_frame)
        automaton = self.build(execution.read() if frame is None else frame, execution.execution_id, execution.task, goal, execution.platform)
        automaton.metadata.update(
            {
                "platform": execution.platform,
                "robot": execution.robot,
                "scenario": execution.scenario,
                "trial": execution.trial,
                "source": f"{execution.shard}#row_group={execution.row_group}",
            }
        )
        return automaton


def build_dataset(
    dataset: Dataset,
    output_dir: str | Path,
    config: dict[str, Any],
    **filters: str,
) -> list[Path]:
    """Write ``<output_dir>/<execution_id>.automaton.json`` for every selected execution.

    Outcome labels are not read: construction never depends on them.
    """
    output_dir = Path(output_dir)
    factory = AutomatonFactory(config)
    references = {e.scenario_key: e for e in dataset.executions() if e.is_reference}
    written: list[Path] = []
    for execution in dataset.executions(**filters):
        path = output_dir / f"{execution.execution_id}.automaton.json"
        save_automaton(factory.build_execution(execution, references.get(execution.scenario_key)), path)
        written.append(path)
    return written
