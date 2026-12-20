"""Unit checks of the baseline building blocks: DTW, the edit distance, and ANODA with its own event abstraction."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from automata_metrics import baselines
from automata_metrics.baselines import EventAbstraction, _dtw_python, anoda_score, dtw_distance, edit_distance


def full_dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Unbanded textbook DTW, normalised by n + m."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = np.linalg.norm(a[i - 1] - b[j - 1]) + min(D[i - 1, j], D[i - 1, j - 1], D[i, j - 1])
    return D[n, m] / (n + m)


def test_dtw_identity_is_zero() -> None:
    x = np.random.default_rng(0).normal(size=(50, 3)).astype(np.float32)
    assert dtw_distance(x, x) == 0.0
    assert _dtw_python(x, x, 10) == 0.0


def test_dtw_matches_textbook_dtw_with_a_wide_band() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(30, 2)), rng.normal(size=(30, 2))
    assert dtw_distance(a, b, band=30) == pytest.approx(full_dtw(a, b), rel=1e-12)
    assert _dtw_python(a, b, 30) == pytest.approx(full_dtw(a, b), rel=1e-12)


def test_dtw_absorbs_a_time_shift_within_the_band() -> None:
    t = np.linspace(0, 1, 100)
    a = np.sin(2 * np.pi * t)[:, None]
    b = np.sin(2 * np.pi * (t - 0.05))[:, None]  # 5 steps late
    euclid = float(np.abs(a - b).mean())
    assert dtw_distance(a, b, band=10) < 0.2 * euclid
    assert dtw_distance(a, b, band=10) == pytest.approx(dtw_distance(b, a, band=10))


def test_dtw_fallback_agrees_with_numba() -> None:
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(100, 7)).astype(np.float32), rng.normal(size=(100, 7)).astype(np.float32)
    assert _dtw_python(a, b, 10) == pytest.approx(dtw_distance(a, b, band=10), rel=1e-5)


@pytest.mark.parametrize("a, b, expected", [
    ("kitten", "sitting", 3), ("", "abc", 3), ("abc", "abc", 0), ("abc", "acb", 2), ("ab", "", 2)])
def test_edit_distance_is_unit_cost_levenshtein(a, b, expected) -> None:
    assert edit_distance(list(a), list(b)) == expected
    assert edit_distance(list(b), list(a)) == expected


def _ramp_then_hold(steps: int = 100, hold_from: int = 60) -> np.ndarray:
    """Two signals: one ramps up and then holds, the other ramps down; (steps, 2)."""
    t = np.linspace(0, 1, steps)
    up = np.minimum(t, t[hold_from])
    return np.stack([up, -t], 1)


def test_anoda_accepts_the_reference_and_flags_a_run_that_stops_early() -> None:
    ref = _ramp_then_hold()
    ab = EventAbstraction.from_reference(ref)
    assert anoda_score(ab, ref, ref) == 0.0
    stopped = ref.copy()
    stopped[30:] = stopped[30]           # the motion stops at 30 % and never reaches the later states
    assert anoda_score(ab, ref, stopped) > 0.0


def test_anoda_abstraction_merges_short_flickers() -> None:
    ref = _ramp_then_hold()
    ab = EventAbstraction.from_reference(ref)
    states = ab.states(ref)
    assert all(n >= 3 for _, n in states[1:]) and sum(n for _, n in states) == len(ref)


def test_core_package_imports_without_the_baselines_extra() -> None:
    code = ("import sys, automata_metrics, automata_metrics.baselines; "
            "print(sorted(m for m in ('hmmlearn', 'sklearn') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    assert out == "[]"
