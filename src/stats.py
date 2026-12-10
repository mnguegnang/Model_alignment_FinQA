"""
Uncertainty and paired comparison (IMPROVEMENT_PLAN P0-2).

The three models answer the same questions, so differences are estimated per
item: a paired bootstrap for any statistic (including ratios such as selective
risk) and McNemar's exact test for binary outcomes.

Sources:
  - Dietterich (1998), Neural Computation 10(7):1895-1923, recommends McNemar's
    test to compare two classifiers on one test set (§3.1).
  - Miller (2024), "Adding Error Bars to Evals", arXiv:2411.00640 — paired
    differences and planning eval size.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


def bootstrap_stat(
    n: int,
    stat: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(point, lo, hi) of `stat(indices)` under item-level resampling.

    `stat` receives an index array into the caller's data so that ratio
    statistics are recomputed on each resample instead of averaged.
    Resamples where `stat` is NaN (e.g. no answered item) are dropped.
    """
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    point = float(stat(np.arange(n)))
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, size=n)) for _ in range(n_boot)], dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return (point, float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (point, float(lo), float(hi))


def mean_ci(values: Sequence[float] | np.ndarray, **kw) -> tuple[float, float, float]:
    arr = np.asarray(list(values), dtype=float)
    return bootstrap_stat(len(arr), lambda idx: float(arr[idx].mean()) if idx.size else float("nan"), **kw)


def ratio_ci(numer: Sequence[float] | np.ndarray, denom: Sequence[float] | np.ndarray, **kw) -> tuple[float, float, float]:
    """CI for sum(numer)/sum(denom) — e.g. selective risk = wrong / answered."""
    a = np.asarray(list(numer), dtype=float)
    b = np.asarray(list(denom), dtype=float)

    def stat(idx: np.ndarray) -> float:
        d = b[idx].sum()
        return float(a[idx].sum() / d) if d > 0 else float("nan")

    return bootstrap_stat(len(a), stat, **kw)


def paired_diff_ci(
    stat_a: Callable[[np.ndarray], float],
    stat_b: Callable[[np.ndarray], float],
    n: int,
    **kw,
) -> tuple[float, float, float]:
    """CI of stat_b - stat_a with the SAME resampled items for both models."""
    return bootstrap_stat(n, lambda idx: stat_b(idx) - stat_a(idx), **kw)


def mcnemar_exact(a: Sequence[bool] | np.ndarray, b: Sequence[bool] | np.ndarray) -> dict:
    """Exact (binomial) McNemar test on paired binary outcomes.

    b01 = a wrong & b right, b10 = a right & b wrong. Two-sided p-value
    = 2 * P(X <= min(b01, b10)), X ~ Bin(b01 + b10, 0.5), capped at 1.
    """
    a_arr = np.asarray(list(a), dtype=bool)
    b_arr = np.asarray(list(b), dtype=bool)
    if a_arr.shape != b_arr.shape:
        raise ValueError("paired sequences differ in length")
    b01 = int((~a_arr & b_arr).sum())
    b10 = int((a_arr & ~b_arr).sum())
    n = b01 + b10
    if n == 0:
        p = 1.0
    else:
        k = min(b01, b10)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
        p = min(1.0, 2 * tail)
    return {"b01": b01, "b10": b10, "p_value": p}


def auroc(scores: Sequence[float] | np.ndarray, labels: Sequence[bool] | np.ndarray) -> float:
    """Area under ROC via the Mann-Whitney U statistic (ties count 1/2)."""
    s = np.asarray(list(scores), dtype=float)
    y = np.asarray(list(labels), dtype=bool)
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (pos.size * neg.size))


def fmt_ci(point: float, lo: float, hi: float, pct: bool = True) -> str:
    if math.isnan(point):
        return "n/a"
    f, unit, d = (100.0, "%", 1) if pct else (1.0, "", 3)
    return f"{point * f:.{d}f}{unit} [{lo * f:.{d}f}, {hi * f:.{d}f}]"
