"""Reader for the dataset format.

<root>/
  metadata.parquet                                   one row per execution
  data/platform=<p>/task=<t>/part-<k>.parquet        samples, one row group per execution

The index stores the shard and row group of every execution, so reading one
execution is a single row-group read. Columns an execution does not have are
null in its row group and are dropped on read: an absent modality is masked,
never zero-filled.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import pyarrow.parquet as pq

METADATA_FILE = "metadata.parquet"
GROUPS = {
    "orientation": ["quat_w", "quat_x", "quat_y", "quat_z"],
    "force": ["force_x", "force_y", "force_z"],
    "torque": ["torque_x", "torque_y", "torque_z"],
    "object": ["object_pos_x", "object_pos_y", "object_pos_z"],
}
PREFIXES = ["joint_pos_", "joint_vel_", "joint_effort_", "hand_joint_pos_", "tactile_", "gripper_"]


@dataclass(frozen=True)
class Execution:
    """One row of the index."""

    root: Path
    execution_id: str
    platform: str
    robot: str
    task: str
    scenario: str
    trial: int
    outcome: str
    is_reference: bool
    controller: str
    frame: str
    shard: str
    row_group: int
    n_samples: int
    goal: tuple[float, float, float] | None = None

    @property
    def success(self) -> bool:
        return self.outcome == "success"

    @property
    def scenario_key(self) -> tuple[str, str, str]:
        return (self.platform, self.task, self.scenario)

    def read(self) -> pd.DataFrame:
        """The execution's samples; columns that are null throughout are dropped."""
        table = pq.ParquetFile(self.root / self.shard).read_row_group(self.row_group)
        df = table.to_pandas()
        if not (df["execution_id"] == self.execution_id).all():
            raise ValueError(f"{self.shard} row group {self.row_group} does not hold {self.execution_id}")
        df = df.drop(columns=["execution_id"])
        return df.dropna(axis=1, how="all").reset_index(drop=True)


class Dataset:
    """A dataset root."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        index = self.root / METADATA_FILE
        if not index.exists():
            raise FileNotFoundError(f"{index} not found")
        self.metadata = pd.read_parquet(index)

    def __iter__(self) -> Iterator[Execution]:
        return iter(self.executions())

    def executions(self, **filters: Any) -> list[Execution]:
        rows = self.metadata
        for key, value in filters.items():
            if value is not None:
                rows = rows[rows[key].astype(str) == str(value)]
        return [self._execution(row) for _, row in rows.iterrows()]

    def scenarios(self, **filters: Any) -> dict[tuple[str, str, str], list[Execution]]:
        groups: dict[tuple[str, str, str], list[Execution]] = {}
        for ex in self.executions(**filters):
            groups.setdefault(ex.scenario_key, []).append(ex)
        return groups

    def _execution(self, row: pd.Series) -> Execution:
        goal = None
        if all(pd.notna(row.get(c)) for c in ("goal_x", "goal_y", "goal_z")):
            goal = (float(row["goal_x"]), float(row["goal_y"]), float(row["goal_z"]))
        return Execution(
            root=self.root, execution_id=str(row["execution_id"]), platform=str(row["platform"]),
            robot=str(row["robot"]), task=str(row["task"]), scenario=str(row["scenario"]),
            trial=int(row["trial"]), outcome=str(row["outcome"]), is_reference=bool(row["is_reference"]),
            controller=str(row["controller"]), frame=str(row["frame"]), shard=str(row["shard"]),
            row_group=int(row["row_group"]), n_samples=int(row["n_samples"]), goal=goal,
        )


def prefixed_columns(df: pd.DataFrame, prefix: str) -> list[str]:
    def index(col: str) -> tuple[int, str]:
        tail = col[len(prefix):]
        return (int(tail), "") if tail.isdigit() else (10**9, tail)

    return sorted((c for c in df.columns if c.startswith(prefix)), key=index)


def tactile_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("tactile_")]
