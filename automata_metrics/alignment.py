from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

T = TypeVar("T")

_ROUND = 12  # cost comparisons ignore float noise below 1e-12


@dataclass(slots=True)
class AlignmentOp(Generic[T]):
    op: str  # match, substitute, delete, insert
    left: T | None
    right: T | None
    cost: float


def sequence_alignment(
    left: list[T],
    right: list[T],
    substitution_cost: Callable[[T, T], float],
    insertion_cost: float = 1.0,
    deletion_cost: float = 1.0,
    exact_match: Callable[[T, T], bool] | None = None,
) -> list[AlignmentOp[T]]:
    """Minimum-cost one-to-one, order-preserving alignment.

    Ties are broken deterministically (paper Sec. V-A): among equal minimum
    costs the alignment with the most exact matches is kept, and remaining ties
    follow the fixed order substitute < delete < insert.
    """
    exact_match = exact_match or (lambda a, b: substitution_cost(a, b) == 0.0)
    n, m = len(left), len(right)
    # key = (rounded cost, -exact matches)
    dp: list[list[tuple[float, int]]] = [[(0.0, 0)] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int, str] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (round(dp[i - 1][0][0] + deletion_cost, _ROUND), 0)
        back[i][0] = (i - 1, 0, "delete")
    for j in range(1, m + 1):
        dp[0][j] = (round(dp[0][j - 1][0] + insertion_cost, _ROUND), 0)
        back[0][j] = (0, j - 1, "insert")
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a, b = left[i - 1], right[j - 1]
            sub = float(substitution_cost(a, b))
            exact = bool(exact_match(a, b))
            candidates = [
                ((round(dp[i - 1][j - 1][0] + sub, _ROUND), dp[i - 1][j - 1][1] - int(exact)), i - 1, j - 1, "match" if exact else "substitute"),
                ((round(dp[i - 1][j][0] + deletion_cost, _ROUND), dp[i - 1][j][1]), i - 1, j, "delete"),
                ((round(dp[i][j - 1][0] + insertion_cost, _ROUND), dp[i][j - 1][1]), i, j - 1, "insert"),
            ]
            key, pi, pj, op = min(candidates, key=lambda c: c[0])  # min() keeps the first of equal keys
            dp[i][j] = key
            back[i][j] = (pi, pj, op)
    ops: list[AlignmentOp[T]] = []
    i, j = n, m
    while i > 0 or j > 0:
        prev = back[i][j]
        if prev is None:
            break
        pi, pj, op = prev
        cost = dp[i][j][0] - dp[pi][pj][0]
        if op in {"match", "substitute"}:
            ops.append(AlignmentOp(op, left[i - 1], right[j - 1], float(cost)))
        elif op == "delete":
            ops.append(AlignmentOp(op, left[i - 1], None, float(cost)))
        else:
            ops.append(AlignmentOp(op, None, right[j - 1], float(cost)))
        i, j = pi, pj
    ops.reverse()
    return ops


def normalized_edit_distance(left: list[str], right: list[str]) -> float:
    """Unit-cost edit distance divided by max(|left|, |right|, 1); lies in [0, 1]."""
    if not left and not right:
        return 0.0
    ops = sequence_alignment(left, right, substitution_cost=lambda a, b: 0.0 if a == b else 1.0)
    total = sum(op.cost for op in ops)
    return float(total / max(len(left), len(right), 1))
