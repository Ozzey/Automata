"""M8: the composite distance with learned weights (paper Eq. (31)).

    min_lambda  sum_ij (y_ij - exp(-d_lambda(A_i, A_j)))^2 + beta ||lambda||^2
    s.t.        lambda >= 0,  sum lambda = 1

d_lambda uses the four composite components (D_S, d_5, d_6, d_U), renormalised
over the applicable ones (d_5 is NaN when neither automaton has a transition).
Targets are y = 1 for a success and y = exp(-1), the lowest attainable score
(every d lies in [0, 1]), for a failure; a target of 0 could never be met and
would reward large components rather than separating ones. M8 is an option:
it needs labeled executions, so evaluation fits it by cross-validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from .distances import DistanceResult

COMPONENTS = ("state", "transition", "structure", "unmatched")
SUCCESS_TARGET = 1.0
FAILURE_TARGET = float(np.exp(-1.0))
RESULT_FIELDS = ("state_distance", "transition_distance", "structural_distance", "unmatched_penalty")


@dataclass(frozen=True)
class LearnedWeights:
    weights: dict[str, float]
    loss: float
    n_pairs: int
    beta: float = 0.0

    def vector(self) -> np.ndarray:
        return np.array([self.weights[c] for c in COMPONENTS], dtype=float)


def component_vector(result: DistanceResult) -> np.ndarray:
    return np.array([getattr(result, f) for f in RESULT_FIELDS], dtype=float)


def weighted_distance(components: Sequence[float] | DistanceResult, weights: Mapping[str, float]) -> float:
    x = component_vector(components) if isinstance(components, DistanceResult) else np.asarray(components, float)
    return float(combine(x[None, :], project_simplex(np.array([weights[c] for c in COMPONENTS], dtype=float)))[0])


def combine(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Row-wise sum_k w_k x_k renormalised over the applicable (non-NaN) components."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    applicable = ~np.isnan(x)
    num = np.where(applicable, x, 0.0) @ w
    den = applicable.astype(float) @ w
    fallback = np.array([np.nanmean(r) if applicable[i].any() else np.nan for i, r in enumerate(x)])
    return np.where(den > 1.0e-12, num / np.maximum(den, 1.0e-12), fallback)


def outcome_targets(success: Sequence[bool]) -> np.ndarray:
    return np.where(np.asarray(success, dtype=bool), SUCCESS_TARGET, FAILURE_TARGET)


def learn_distance_weights(
    components: Sequence[Sequence[float]],
    targets: Sequence[float],
    beta: float = 1.0e-3,
    max_iter: int = 500,
    tol: float = 1.0e-9,
) -> LearnedWeights:
    x = np.asarray(components, dtype=float).reshape(-1, len(COMPONENTS))
    y = np.asarray(targets, dtype=float).reshape(-1)
    if x.shape[0] != y.size or y.size == 0:
        raise ValueError("need one target per component row")
    w0 = np.full(len(COMPONENTS), 1.0 / len(COMPONENTS))
    result = minimize(
        lambda w: _loss(w, x, y, beta),
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(COMPONENTS),
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": int(max_iter), "ftol": float(tol), "disp": False},
    )
    w = project_simplex(result.x) if result.success else _projected_gradient(x, y, beta, w0, max_iter, tol)
    return LearnedWeights(dict(zip(COMPONENTS, map(float, w))), _loss(w, x, y, beta), int(y.size), float(beta))


def _loss(w: np.ndarray, x: np.ndarray, y: np.ndarray, beta: float) -> float:
    return float(np.sum((y - np.exp(-combine(x, w))) ** 2) + beta * np.sum(w * w))


def _projected_gradient(x, y, beta, w0, max_iter, tol) -> np.ndarray:
    w, step = project_simplex(w0), 0.1
    for _ in range(max_iter):
        grad = np.array([(_loss(w + h, x, y, beta) - _loss(w - h, x, y, beta)) / 2e-6
                         for h in np.eye(len(w)) * 1e-6])
        cand = project_simplex(w - step * grad)
        if _loss(cand, x, y, beta) <= _loss(w, x, y, beta) + tol:
            if np.linalg.norm(cand - w) < tol:
                return cand
            w = cand
        else:
            step *= 0.5
    return w


def project_simplex(vector: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex."""
    v = np.maximum(np.asarray(vector, dtype=float), 0.0)
    if v.sum() > 0 and abs(v.sum() - 1.0) < 1.0e-12:
        return v
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    active = np.nonzero(u * np.arange(1, len(v) + 1) > css - 1.0)[0]
    if active.size == 0:
        return np.full_like(v, 1.0 / len(v))
    theta = (css[active[-1]] - 1.0) / float(active[-1] + 1)
    w = np.maximum(v - theta, 0.0)
    return w / w.sum()
