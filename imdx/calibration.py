"""Probability calibration.

A calibrator is kept only when it lowers Brier by at least 1e-4 on the
dev months, using leave-one-month-out. Otherwise the raw logistic
probabilities are used. The threshold rule needs this to be checked,
because p* = 2/22 is a statement about real probabilities.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from imdx.metrics import brier


class PlattCalibrator:
    def __init__(self):
        self.lr_ = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)

    def fit(self, p, y):
        self.lr_.fit(np.asarray(p, dtype=float).reshape(-1, 1), np.asarray(y).astype(int))
        return self

    def transform(self, p) -> np.ndarray:
        return self.lr_.predict_proba(np.asarray(p, dtype=float).reshape(-1, 1))[:, 1]


class IsotonicCalibrator:
    def __init__(self):
        self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, p, y):
        self.iso_.fit(np.asarray(p, dtype=float), np.asarray(y).astype(int))
        return self

    def transform(self, p) -> np.ndarray:
        return np.asarray(self.iso_.predict(np.asarray(p, dtype=float)), dtype=float)


def _fit(method: str, p, y):
    if method == "platt":
        return PlattCalibrator().fit(p, y)
    if method == "isotonic":
        return IsotonicCalibrator().fit(p, y)
    raise ValueError(method)


def leave_one_fold_brier(fold_ps: list[np.ndarray], fold_ys: list[np.ndarray], method: str) -> float:
    """Fit on every dev month except one, score the held month, pool the rows."""
    calibrated = []
    actual = []
    for held in range(len(fold_ps)):
        p_train = np.concatenate([fold_ps[i] for i in range(len(fold_ps)) if i != held])
        y_train = np.concatenate([fold_ys[i] for i in range(len(fold_ys)) if i != held])
        model = _fit(method, p_train, y_train)
        calibrated.append(model.transform(fold_ps[held]))
        actual.append(fold_ys[held])
    return brier(np.concatenate(actual), np.concatenate(calibrated))


def choose_calibrator(fold_ps: list[np.ndarray], fold_ys: list[np.ndarray], min_gain: float = 1e-4) -> dict:
    """Return the chosen method and the dev Brier of each option.

    'none' wins unless Platt or isotonic improves pooled dev Brier by
    at least min_gain. Ties go to the simpler option (none, then Platt).
    """
    y = np.concatenate(fold_ys)
    p = np.concatenate(fold_ps)
    scores = {"none": brier(y, p)}
    for method in ("platt", "isotonic"):
        scores[method] = leave_one_fold_brier(fold_ps, fold_ys, method)
    chosen = "none"
    best = scores["none"]
    for method in ("platt", "isotonic"):
        if scores[method] <= best - min_gain:
            chosen = method
            best = scores[method]
    return {"chosen": chosen, "brier": scores}
