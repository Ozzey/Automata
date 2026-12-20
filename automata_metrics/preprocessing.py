from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .dataset import GROUPS, prefixed_columns, tactile_columns
from .task_spec import resolve_task_spec

FORCE = "force"    # the contact signal F (force, tactile, or gripper closure; see signals.contact)
TORQUE = "torque"
OBJECT = "object"
GOAL = "goal"
ORIENTATION = "orientation"


@dataclass(slots=True)
class Trajectory:
    name: str
    task_type: str
    time: np.ndarray
    ee_position: np.ndarray
    joint_position: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    object_position: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    goal_position: np.ndarray | None = None
    orientation: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # unit quaternions w, x, y, z
    # Observed modalities. A missing modality is masked, never zero-filled.
    modalities: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.time.shape[0])

    @property
    def duration(self) -> float:
        return float(self.time[-1] - self.time[0]) if self.n_samples > 1 else 0.0

    def has(self, modality: str) -> bool:
        return modality in self.modalities


@dataclass(slots=True)
class FeatureSignal:
    values: dict[str, np.ndarray]

    def __getitem__(self, key: str) -> np.ndarray:
        return self.values[key]

    def __contains__(self, key: str) -> bool:
        return key in self.values


class TrajectoryPreprocessor:
    """Read a canonical trajectory and derive the signals of paper Sec. IV-A.

    Signals stay in physical units and are filtered with fixed constants; no
    per-trajectory amplitude normalization is applied. The only per-execution
    operation is the tare: the median of F and M over the rest window before the
    first motion onset (``signals.tare_until_motion``) or over a fixed initial
    window (``signals.tare_duration``) is subtracted, without rescaling.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.pp_cfg = config.get("preprocessing", {}) or {}

    def from_dataframe(
        self,
        df: pd.DataFrame,
        name: str,
        task_type: str,
        spec: Mapping[str, Any] | None = None,
        goal: tuple[float, float, float] | None = None,
    ) -> Trajectory:
        spec = spec or resolve_task_spec(self.config, task_type)
        signals = spec.get("signals", {}) or {}
        missing = [c for c in ("time", "pos_x", "pos_y", "pos_z") if c not in df.columns]
        if missing:
            raise ValueError(f"{name}: missing required columns {missing}")
        df = df.sort_values("time", kind="stable").reset_index(drop=True)
        time = df["time"].to_numpy(dtype=float)
        keep = np.r_[True, np.diff(time) > float(self.pp_cfg.get("min_dt", 1.0e-6))]
        df, time = df[keep].reset_index(drop=True), time[keep]
        time = time - time[0]

        modalities: set[str] = set()
        ee_position = self._smooth(df[["pos_x", "pos_y", "pos_z"]].to_numpy(dtype=float))
        tare_window = self._tare_window(ee_position, time, signals, spec)
        contact = str(signals.get("contact", "force"))
        if contact == "force":
            contact_cols = GROUPS["force"] if all(c in df.columns for c in GROUPS["force"]) else []
        elif contact == "tactile":
            contact_cols = tactile_columns(df)
        elif contact == "gripper":
            contact_cols = [c for c in signals.get("gripper_columns") or [] if c in df.columns]
        else:
            raise ValueError(f"task '{task_type}': signals.contact must be 'force', 'tactile' or 'gripper', got '{contact}'")
        if contact == "gripper" and contact_cols:
            # Closure = fixed fully-open reading minus the reading (gripper units); no rescaling.
            df = df.copy()
            df[contact_cols] = float(signals["gripper_open"]) - df[contact_cols].astype(float)
        # A gripper closure is an absolute position, not a sensor with a rest offset: never tared.
        force = self._block(df, contact_cols, time, signals, FORCE, modalities, 0.0 if contact == "gripper" else tare_window)
        torque_cols = GROUPS["torque"] if all(c in df.columns for c in GROUPS["torque"]) else []
        torque = self._block(df, torque_cols, time, signals, TORQUE, modalities, tare_window)
        object_cols = GROUPS["object"] if all(c in df.columns for c in GROUPS["object"]) else []
        obj = self._block(df, object_cols, time, {}, OBJECT, modalities, 0.0)
        orientation = np.zeros((len(df), 0))
        if all(c in df.columns for c in GROUPS["orientation"]):
            quat = df[GROUPS["orientation"]].to_numpy(dtype=float)
            norm = np.linalg.norm(quat, axis=1, keepdims=True)
            if np.all(norm > 0.0):
                orientation = quat / norm
                modalities.add(ORIENTATION)
        goal_arr = None
        if goal is not None:
            goal_arr = np.asarray(goal, dtype=float)
            modalities.add(GOAL)

        return Trajectory(
            name=name,
            task_type=task_type,
            time=time,
            ee_position=ee_position,
            joint_position=self._smooth(df[prefixed_columns(df, "joint_pos_")].to_numpy(dtype=float)),
            force=force,
            torque=torque,
            object_position=obj,
            goal_position=goal_arr,
            orientation=orientation,
            modalities=modalities,
            metadata={"rows": int(len(df)), "contact_signal": contact, "contact_columns": list(contact_cols),
                      "tare_window_s": float(tare_window)},
        )

    def compute_features(self, trajectory: Trajectory) -> FeatureSignal:
        time = trajectory.time
        pos = trajectory.ee_position
        velocity = self._gradient(pos, time)
        values: dict[str, np.ndarray] = {
            "ee_speed": np.linalg.norm(velocity, axis=1),
            "xy_speed": np.linalg.norm(velocity[:, :2], axis=1),
            "z_speed": velocity[:, 2],
            "ee_disp_from_start": np.linalg.norm(pos - pos[0], axis=1),
            "xy_disp_from_start": np.linalg.norm(pos[:, :2] - pos[0, :2], axis=1),
            "z_delta_from_start": pos[:, 2] - pos[0, 2],
            "z": pos[:, 2],
            "path_length": np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))],
        }
        if trajectory.has(GOAL):
            goal_distance = np.linalg.norm(pos - trajectory.goal_position, axis=1)
            values["goal_distance"] = goal_distance
            # Fraction of the initial distance to the goal that has been covered (dimensionless).
            values["goal_progress"] = 1.0 - goal_distance / max(float(goal_distance[0]), 1.0e-9)
        if trajectory.has(OBJECT):
            obj = trajectory.object_position
            values["object_disp_from_start"] = np.linalg.norm(obj - obj[0], axis=1)
            values["object_rise"] = obj[:, 2] - obj[0, 2]
            values["object_speed"] = np.linalg.norm(self._gradient(obj, time), axis=1)
            values["object_ee_distance"] = np.linalg.norm(obj - pos, axis=1)
        if trajectory.has(ORIENTATION):
            q = trajectory.orientation
            # Angle between the body z axis and the world z axis: cos = 1 - 2 (x^2 + y^2).
            values["tilt"] = np.arccos(np.clip(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0))
        if trajectory.has(FORCE):
            values["force_mag"] = np.linalg.norm(trajectory.force, axis=1)
        if trajectory.has(TORQUE):
            values["torque_mag"] = np.linalg.norm(trajectory.torque, axis=1)
        if trajectory.has(OBJECT) and trajectory.has(GOAL):
            values["object_goal_distance"] = np.linalg.norm(trajectory.object_position - trajectory.goal_position, axis=1)
        return FeatureSignal(values)

    def _tare_window(self, ee_position: np.ndarray, time: np.ndarray, signals: Mapping[str, Any], spec: Mapping[str, Any]) -> float:
        """Length of the rest window used for the tare (s); 0 disables it.

        ``tare_until_motion`` ends the window at the first sustained motion onset,
        detected with the task's own motion threshold (events.motion), so the
        window adapts to when the robot starts moving without using any other
        execution. Otherwise ``tare_duration`` gives a fixed window.
        """
        if not signals.get("tare_until_motion", False):
            return float(signals.get("tare_duration") or 0.0)
        motion = ((spec.get("events") or {}).get("motion") or {})
        speed = np.linalg.norm(self._gradient(ee_position, time), axis=1)
        moving = speed >= float(motion.get("speed_on", 0.01))
        run = max(1, int(np.ceil(float(motion.get("min_duration", 0.0)) / max(float(np.median(np.diff(time))), 1e-9)))) if len(time) > 1 else 1
        count = 0
        for i, flag in enumerate(moving):
            count = count + 1 if flag else 0
            if count >= run:
                return float(time[i - run + 1])
        return float(time[-1]) if len(time) else 0.0

    def _block(self, df, columns, time, signals, modality, modalities, window: float) -> np.ndarray:
        if not columns:
            return np.zeros((len(df), 0), dtype=float)
        modalities.add(modality)
        block = self._smooth(df[list(columns)].to_numpy(dtype=float))
        if window > 0.0:
            rest = block[time <= window]
            if rest.shape[0]:
                block = block - np.median(rest, axis=0)
                if signals.get("tare_clip_negative", False):
                    block = np.maximum(block, 0.0)
        return block

    def _smooth(self, arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        window = int(self.pp_cfg.get("smoothing_window", 1))
        if arr.shape[1] == 0 or window <= 1 or arr.shape[0] < 3:
            return arr
        window = min(window, arr.shape[0])
        kernel = np.ones(window) / window
        padded = np.pad(arr, ((window // 2, window - 1 - window // 2), (0, 0)), mode="edge")
        return np.column_stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(arr.shape[1])])

    @staticmethod
    def _gradient(arr: np.ndarray, time: np.ndarray) -> np.ndarray:
        if arr.shape[0] < 2 or arr.shape[1] == 0:
            return np.zeros_like(arr)
        return np.gradient(arr, time, axis=0)
