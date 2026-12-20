from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .preprocessing import FeatureSignal, Trajectory


@dataclass(slots=True)
class Event:
    name: str
    index: int
    time: float
    value: float | None = None


@dataclass(slots=True)
class EventResult:
    events: list[Event]
    masks: dict[str, np.ndarray]
    thresholds: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def first_index(self, event_name: str) -> int | None:
        matches = [e.index for e in self.events if e.name == event_name]
        return min(matches) if matches else None

    def last_index(self, event_name: str) -> int | None:
        matches = [e.index for e in self.events if e.name == event_name]
        return max(matches) if matches else None


class EventDetector:
    """Threshold-crossing event detection with fixed task-level thresholds.

    The thresholds epsilon^det come from the task specification (physical
    units) and are identical for the reference and every query. They only
    locate event times; no metric compares them (paper Sec. IV-A). Derived
    events (alignment, insertion, sliding, manipulation) are emitted only when
    their condition is observed, so a failed execution may lack them.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config

    def detect(self, trajectory: Trajectory, features: FeatureSignal, spec: Mapping[str, Any]) -> EventResult:
        n = trajectory.n_samples
        time = trajectory.time
        if n == 0:
            return EventResult([], {}, {})
        ev_cfg = spec.get("events", {}) or {}
        wanted = set((spec.get("phase_events") or {}).keys())
        events: list[Event] = []
        thresholds: dict[str, float] = {}
        masks: dict[str, np.ndarray] = {}

        motion_cfg = ev_cfg.get("motion", {}) or {}
        speed_on = float(motion_cfg.get("speed_on", 0.01))
        motion_mask = self._clean_mask(features["ee_speed"] >= speed_on, time, motion_cfg)
        masks["motion"] = motion_mask
        thresholds["speed_on"] = speed_on
        self._append_edges(events, "motion_onset", "motion_offset", motion_mask, time, features["ee_speed"])
        motion_on = self._first_true(motion_mask)
        if "motion_start" in wanted and motion_on is not None:
            events.append(Event("motion_start", motion_on, float(time[motion_on]), float(features["ee_speed"][motion_on])))

        contact_mask = np.zeros(n, dtype=bool)
        if "force_mag" in features:
            contact_cfg = ev_cfg.get("contact", {}) or {}
            force_on = float(contact_cfg.get("force_on", 3.0))
            force_off = float(contact_cfg.get("hysteresis_ratio", 1.0)) * force_on
            contact_mask = self._hysteresis(features["force_mag"], force_on, force_off)
            max_height = contact_cfg.get("max_height")
            if max_height is not None:
                # Task geometry: contact is admissible only near the object/work surface.
                contact_mask &= trajectory.ee_position[:, 2] <= float(max_height)
                thresholds["contact_max_height"] = float(max_height)
            contact_mask = self._clean_mask(contact_mask, time, contact_cfg)
            thresholds.update({"force_on": force_on, "force_off": force_off})
            self._append_edges(events, "contact_onset", "contact_release", contact_mask, time, features["force_mag"])
        masks["contact"] = contact_mask

        contact_on = self._first_true(contact_mask)
        if contact_on is not None:
            if "insertion_onset" in wanted:
                idx, thr = self._insertion_onset(trajectory, contact_mask, contact_on, ev_cfg)
                thresholds.update(thr)
                if idx is not None:
                    depth = float(trajectory.ee_position[contact_on, 2] - trajectory.ee_position[idx, 2])
                    events.append(Event("insertion_onset", idx, float(time[idx]), depth))
            if "alignment_onset" in wanted:
                stop = next((e.index for e in events if e.name == "insertion_onset"), n - 1)
                idx, thr = self._alignment_onset(trajectory, features, contact_mask, contact_on, stop, ev_cfg)
                thresholds.update(thr)
                if idx is not None:
                    events.append(Event("alignment_onset", idx, float(time[idx]), float(features["ee_speed"][idx])))
            if "sliding_onset" in wanted:
                idx, thr = self._sliding_onset(trajectory, features, contact_mask, contact_on, ev_cfg)
                thresholds.update(thr)
                if idx is not None:
                    events.append(Event("sliding_onset", idx, float(time[idx]), float(features["xy_speed"][idx])))
            if "manipulation_onset" in wanted:
                idx, thr = self._manipulation_onset(trajectory, contact_mask, contact_on, ev_cfg)
                thresholds.update(thr)
                if idx is not None:
                    events.append(Event("manipulation_onset", idx, float(time[idx]), None))
            if "lift_onset" in wanted:
                idx, thr = self._lift_onset(trajectory, contact_mask, contact_on, ev_cfg)
                thresholds.update(thr)
                if idx is not None:
                    rise = float(trajectory.ee_position[idx, 2] - trajectory.ee_position[contact_on, 2])
                    events.append(Event("lift_onset", idx, float(time[idx]), rise))

        for name, pred in (ev_cfg.get("predicates") or {}).items():
            if name not in wanted:
                continue
            found, thr = self._predicate_events(name, pred, features, time)
            events.extend(found)
            thresholds.update(thr)

        events.sort(key=lambda e: (e.index, e.name))
        return EventResult(events=events, masks=masks, thresholds=thresholds)

    def _predicate_events(self, name: str, pred: Mapping[str, Any], features: FeatureSignal, time: np.ndarray):
        """Threshold-crossing events on any derived signal (paper Sec. IV-A, e.g. e_move, e_goal).

        ``signal`` names a derived signal (preprocessing.compute_features), ``op``
        is '>=' or '<=', ``value`` the fixed threshold in the signal's unit. The
        condition must hold for ``min_duration`` s; ``mode: first`` emits only the
        first onset, ``every`` each onset. A signal whose modality is not
        observed yields no event (the phase is then absent, never fabricated).
        """
        signal = str(pred["signal"])
        if signal not in features:
            return [], {}
        x = features[signal]
        value = float(pred["value"])
        op = str(pred.get("op", ">="))
        if op not in (">=", "<="):
            raise ValueError(f"events.predicates.{name}.op must be '>=' or '<=', got '{op}'")
        mask = self._clean_mask(x >= value if op == ">=" else x <= value, time, pred)
        onsets = np.where(np.diff(mask.astype(int), prepend=0) == 1)[0]
        if str(pred.get("mode", "first")) == "first":
            onsets = onsets[:1]
        found = [Event(name, int(i), float(time[i]), float(x[i])) for i in onsets]
        return found, {f"{name}:{signal}{op}": value}

    def _insertion_onset(self, trajectory, contact_mask, contact_on, ev_cfg):
        min_depth = float((ev_cfg.get("insertion") or {}).get("min_depth", 0.015))
        z = trajectory.ee_position[:, 2]
        depth = z[contact_on] - z
        idx = self._first_index((np.arange(len(z)) >= contact_on) & contact_mask & (depth >= min_depth))
        return idx, {"insertion_depth": min_depth}

    def _alignment_onset(self, trajectory, features, contact_mask, contact_on, stop, ev_cfg):
        cfg = ev_cfg.get("alignment") or {}
        max_speed = float(cfg.get("max_speed", 0.01))
        cond = contact_mask & (features["ee_speed"] <= max_speed)
        run = self._samples(float(cfg.get("min_duration", 0.05)), trajectory.time)
        idx = self._first_sustained(cond, contact_on + 1, stop - 1, run)
        return idx, {"alignment_speed": max_speed}

    def _sliding_onset(self, trajectory, features, contact_mask, contact_on, ev_cfg):
        cfg = ev_cfg.get("sliding") or {}
        min_disp = float(cfg.get("min_xy_displacement", 0.025))
        min_speed = float(cfg.get("min_xy_speed", 0.010))
        pos = trajectory.ee_position
        xy_disp = np.linalg.norm(pos[:, :2] - pos[contact_on, :2], axis=1)
        cond = (np.arange(len(pos)) >= contact_on) & contact_mask & ((xy_disp >= min_disp) | (features["xy_speed"] >= min_speed))
        return self._first_index(cond), {"xy_displacement": min_disp, "xy_speed": min_speed}

    def _manipulation_onset(self, trajectory, contact_mask, contact_on, ev_cfg):
        min_disp = float((ev_cfg.get("manipulation") or {}).get("min_displacement", 0.02))
        pos = trajectory.ee_position
        disp = np.linalg.norm(pos - pos[contact_on], axis=1)
        cond = (np.arange(len(pos)) >= contact_on) & contact_mask & (disp >= min_disp)
        return self._first_index(cond), {"manipulation_displacement": min_disp}

    def _lift_onset(self, trajectory, contact_mask, contact_on, ev_cfg):
        cfg = ev_cfg.get("lift") or {}
        min_rise = float(cfg.get("min_rise", 0.03))
        z = trajectory.ee_position[:, 2]
        cond = (np.arange(len(z)) >= contact_on) & (z - z[contact_on] >= min_rise)
        if cfg.get("require_contact", True):
            cond &= contact_mask
        return self._first_index(cond), {"lift_rise": min_rise}

    @staticmethod
    def _hysteresis(signal: np.ndarray, on: float, off: float) -> np.ndarray:
        out = np.zeros(len(signal), dtype=bool)
        active = False
        for i, value in enumerate(signal):
            if not active and value >= on:
                active = True
            elif active and value < off:
                active = False
            out[i] = active
        return out

    def _append_edges(self, events, on_name, off_name, mask, time, value) -> None:
        edges = np.diff(mask.astype(int), prepend=0)
        for idx in np.where(edges == 1)[0]:
            events.append(Event(on_name, int(idx), float(time[idx]), float(value[idx])))
        # The off-event starts at the first sample outside the mask.
        for idx in np.where(edges == -1)[0]:
            events.append(Event(off_name, int(idx), float(time[idx]), float(value[idx])))

    def _clean_mask(self, mask: np.ndarray, time: np.ndarray, cfg: Mapping[str, Any]) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool).copy()
        if mask.size < 2:
            return mask
        min_samples = self._samples(float(cfg.get("min_duration", 0.0)), time)
        gap_samples = self._samples(float(cfg.get("fill_gap_duration", 0.0)), time)
        mask = self._remove_short_runs(mask, min_samples)
        if gap_samples > 1:
            mask = ~self._remove_short_runs(~mask, gap_samples)
        return mask

    @staticmethod
    def _samples(duration: float, time: np.ndarray) -> int:
        if duration <= 0.0 or len(time) < 2:
            return 1
        dt = max(float(np.median(np.diff(time))), 1.0e-9)
        return max(1, int(np.ceil(duration / dt)))

    @staticmethod
    def _remove_short_runs(mask: np.ndarray, min_samples: int) -> np.ndarray:
        if min_samples <= 1:
            return mask
        out = mask.copy()
        start = None
        for i, val in enumerate(np.r_[out, False]):
            if val and start is None:
                start = i
            elif not val and start is not None:
                if i - start < min_samples:
                    out[start:i] = False
                start = None
        return out

    @staticmethod
    def _first_sustained(mask: np.ndarray, start: int, stop: int, run: int) -> int | None:
        start, stop = max(0, start), min(len(mask) - 1, stop)
        count = 0
        for idx in range(start, stop + 1):
            count = count + 1 if bool(mask[idx]) else 0
            if count >= run:
                return idx - run + 1
        return None

    @staticmethod
    def _first_true(mask: np.ndarray) -> int | None:
        idx = np.where(mask)[0]
        return int(idx[0]) if idx.size else None

    @staticmethod
    def _first_index(cond: np.ndarray) -> int | None:
        idx = np.where(cond)[0]
        return int(idx[0]) if idx.size else None
