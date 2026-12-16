"""Exact multiclass selection with shared labels and a broken-pair diagnostic."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Audit:
    winner: int
    queries: int
    tolerance: int


def certify(pred, classes, ask):
    """pred[head, view, item]; ask(i) returns the first view's integer label."""
    p = np.asarray(pred)
    if p.ndim != 3 or 0 in p.shape or p.dtype.kind not in "iu":
        raise ValueError("Expected nonempty integer predictions [heads, views, items]")
    if not isinstance(classes, int) or classes < 2 or p.min() < 0 or p.max() >= classes:
        raise ValueError("Invalid class range")
    heads, views, items = p.shape
    counts = np.eye(classes, dtype=np.int64)[p].sum(axis=1)
    delta = counts[:, None] - counts[None, :]
    floor = delta.min(axis=-1)
    lower = floor.sum(axis=-1)
    # An earlier rival wins ties. Rows are candidates, columns are rivals.
    required = np.tril(np.ones((heads, heads), dtype=int), -1)
    known = np.full(items, -1)
    span = delta.max(axis=-1) - floor
    for step in range(items + 1):
        winners = np.flatnonzero((lower >= required).all(axis=1))
        if len(winners):
            winner = int(winners[0])
            break
        alive = (-lower.T >= required).all(axis=1)
        priority = span[alive][:, alive].sum(axis=(0, 1))
        priority[known >= 0] = -1
        i = int(priority.argmax())
        if priority[i] <= 0:
            raise ArithmeticError("No informative query remains")
        y = ask(i)
        if not isinstance(y, (int, np.integer)) or isinstance(y, bool) or not 0 <= y < classes:
            raise ValueError("Expected one integer class per item")
        known[i] = y
        lower += delta[:, :, i, y] - floor[:, :, i]
    else:
        raise ArithmeticError("No certified winner")

    # A broken item lets each non-original view have its own arbitrary label.
    tolerance = items
    for rival in range(heads):
        if rival == winner:
            continue
        diff = delta[winner, rival]
        shared = diff.min(axis=1)
        observed = np.flatnonzero(known >= 0)
        shared[observed] = diff[observed, known[observed]]
        first = p[winner, 0]
        other = p[rival, 0]
        broken = -(first != other).astype(int)
        broken[observed] = ((first[observed] == known[observed]).astype(int)
                            - (other[observed] == known[observed]).astype(int))
        broken -= (p[winner, 1:] != p[rival, 1:]).sum(axis=0)
        losses = np.sort(shared - broken)[::-1].cumsum()
        slack = lower[winner, rival] - required[winner, rival]
        tolerance = min(tolerance, int(np.searchsorted(losses, slack, side="right")))
    return Audit(winner, step, tolerance)
