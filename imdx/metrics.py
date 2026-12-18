"""Scoring functions. Expected cost uses the brief's per-job costs."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from imdx.config import C_FN, C_FP, C_REVIEW, SEED, THRESHOLD


def auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def brier(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def logloss(y, p) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return float(log_loss(y, p, labels=[0, 1]))


def _edges(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin edges for ECE.

    A constant score has one bin. Returning no edges used to make ECE
    come out as 0 even when the constant was wrong.
    """
    p = np.asarray(p, dtype=float)
    if np.unique(np.round(p, 10)).size < 2:
        return np.array([-0.5, 1.5])
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(p, qs)
    edges = np.unique(edges)
    if edges.size < 2:
        return np.array([p.min() - 1e-6, p.max() + 1e-6])
    edges = edges.astype(float)
    edges[0] = min(edges[0], p.min()) - 1e-12
    edges[-1] = max(edges[-1], p.max()) + 1e-12
    return edges


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error with quantile bins.

    Constant predictions use a single bin, so ECE is |mean(p) - mean(y)|
    rather than a silent 0.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return float("nan")
    if np.unique(np.round(p, 10)).size < 2:
        return float(abs(p.mean() - y.mean()))
    edges = _edges(p, n_bins)
    bins = np.digitize(p, edges[1:-1], right=False)
    total = 0.0
    n = len(y)
    for b in np.unique(bins):
        mask = bins == b
        weight = mask.sum() / n
        total += weight * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def reliability_table(y, p, n_bins: int = 10) -> list[dict]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = _edges(p, n_bins)
    if np.unique(np.round(p, 10)).size < 2:
        return [
            {
                "bin": 0,
                "n": int(len(y)),
                "mean_p": float(p.mean()),
                "mean_y": float(y.mean()),
            }
        ]
    bins = np.digitize(p, edges[1:-1], right=False)
    rows = []
    for b in range(int(bins.max()) + 1):
        mask = bins == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin": int(b),
                "n": int(mask.sum()),
                "mean_p": float(p[mask].mean()),
                "mean_y": float(y[mask].mean()),
            }
        )
    return rows


def expected_cost(
    y,
    p,
    threshold: float = THRESHOLD,
    review=None,
    c_fp: float = C_FP,
    c_fn: float = C_FN,
    c_review: float = C_REVIEW,
) -> float:
    """Mean cost per job.

    Alert (p > threshold) costs c_fp on a success and 0 on a failure.
    Letting it through costs c_fn on a failure and 0 on a success.
    Review costs c_review either way.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    review_mask = np.zeros(len(y), dtype=bool) if review is None else np.asarray(review, dtype=bool)
    alert = (p > threshold) & ~review_mask
    ok = (p <= threshold) & ~review_mask
    cost = np.zeros(len(y), dtype=float)
    cost[review_mask] = c_review
    cost[alert & (y == 0)] = c_fp
    cost[ok & (y == 1)] = c_fn
    return float(cost.mean())


def alert_share(p, threshold: float = THRESHOLD, review=None) -> float:
    p = np.asarray(p, dtype=float)
    alert = p > threshold
    if review is not None:
        alert = alert & ~np.asarray(review, dtype=bool)
    return float(np.mean(alert))


def bootstrap_diff(y, score_a, score_b, fn, n_boot: int = 1000, seed: int = SEED):
    """Percentile interval for fn(y, a) - fn(y, b) on resampled rows.

    The point estimate is the full-sample difference. The interval is the
    2.5 and 97.5 percentiles of the bootstrap differences.
    """
    y = np.asarray(y)
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    point = float(fn(y, a) - fn(y, b))
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(fn(y[idx], a[idx]) - fn(y[idx], b[idx]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n_boot": int(len(diffs))}


def separation_auc(y, x) -> dict:
    """AUC of a single numeric column, plus max(AUC, 1-AUC).

    The flipped value is the one that does not depend on which direction
    the column points. A raw AUC near 0 is separation, not 'no signal'.
    """
    y = np.asarray(y).astype(int)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    raw = float(roc_auc_score(y[ok], x[ok]))
    return {"auc": raw, "separation": float(max(raw, 1.0 - raw)), "n": int(ok.sum())}
