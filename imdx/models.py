"""Three model families: a constant prior, logistic regression, LightGBM.

The served model is logistic regression. Its reasons are
coefficient x (value - training mean), summed back to the raw column.
LightGBM reasons use the booster's pred_contrib (TreeSHAP). That path
is tested; it is not what the champion returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from imdx.config import SEED
from imdx.features import DesignMatrix, TreeFrame


def _sigmoid(logit: np.ndarray) -> np.ndarray:
    # Stable enough for these scores; clip only to avoid overflow.
    logit = np.clip(logit, -30, 30)
    return 1.0 / (1.0 + np.exp(-logit))


def _top_from_grouped(grouped: np.ndarray, names: list[str], k: int = 3) -> list[list[dict]]:
    order = np.argsort(-np.abs(grouped), axis=1)
    out: list[list[dict]] = []
    for i in range(grouped.shape[0]):
        reasons = []
        for j in order[i, :k]:
            reasons.append({"feature": names[j], "contribution": float(grouped[i, j])})
        out.append(reasons)
    return out


def _group_sum(contrib: np.ndarray, groups: list[str]) -> tuple[np.ndarray, list[str]]:
    names = list(dict.fromkeys(groups))
    index = {name: i for i, name in enumerate(names)}
    grouped = np.zeros((contrib.shape[0], len(names)), dtype=float)
    for j, name in enumerate(groups):
        grouped[:, index[name]] += contrib[:, j]
    return grouped, names


class PriorModel:
    """Predict the training failure rate for every row."""

    def __init__(self):
        self.rate_ = 0.2

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "PriorModel":
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.rate_, dtype=float)

    def explain(self, df: pd.DataFrame) -> list[list[dict]]:
        return [[{"feature": "base_rate", "contribution": 0.0}] for _ in range(len(df))]


class LinearFailModel:
    """L2 logistic regression on a DesignMatrix.

    base + sum(coefficient x (x - training mean)) equals the logit.
    base is intercept + coefficient · training mean.
    """

    def __init__(self, C: float = 0.03, engineered: bool = True, use_tenant: bool = True, mode: str = "hand"):
        self.C = C
        self.engineered = engineered
        self.use_tenant = use_tenant
        self.mode = mode
        self.design_ = DesignMatrix(engineered=engineered, use_tenant=use_tenant, mode=mode if engineered else "none")
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.means_: np.ndarray | None = None

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "LinearFailModel":
        self.design_.fit(df)
        x = self.design_.transform(df)
        clf = LogisticRegression(
            C=self.C,
            solver="lbfgs",
            max_iter=1000,
            random_state=SEED,
        )
        clf.fit(x, y)
        self.coef_ = clf.coef_.ravel().astype(float)
        self.intercept_ = float(clf.intercept_[0])
        self.means_ = x.mean(axis=0)
        return self

    def logits(self, df: pd.DataFrame) -> np.ndarray:
        x = self.design_.transform(df)
        return self.intercept_ + x @ self.coef_

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return _sigmoid(self.logits(df))

    def contributions(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Return per-column contributions, grouped contributions, group names.

        per-column: coef * (x - mean). Sums with the base to the logit.
        """
        x = self.design_.transform(df)
        column = self.coef_ * (x - self.means_)
        grouped, names = _group_sum(column, self.design_.groups_)
        return column, grouped, names

    def base_logit(self) -> float:
        return float(self.intercept_ + self.means_ @ self.coef_)

    def explain(self, df: pd.DataFrame) -> list[list[dict]]:
        _column, grouped, names = self.contributions(df)
        return _top_from_grouped(grouped, names, k=3)


class TreeFailModel:
    """LightGBM without tenant_id. Reasons are pred_contrib (TreeSHAP)."""

    def __init__(self, params: dict | None = None):
        self.params = dict(params or {})
        self.frame_ = TreeFrame()
        self.clf_: LGBMClassifier | None = None

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "TreeFailModel":
        self.frame_.fit(df)
        x = self.frame_.transform(df)
        params = {
            "objective": "binary",
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 8,
            "min_child_samples": 50,
            "subsample": 1.0,
            "subsample_freq": 1,
            "colsample_bytree": 1.0,
            "reg_lambda": 1.0,
            "random_state": SEED,
            "n_jobs": 1,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
        }
        params.update(self.params)
        self.clf_ = LGBMClassifier(**params)
        self.clf_.fit(x, y, categorical_feature=self.frame_.categorical_index_)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        x = self.frame_.transform(df)
        return self.clf_.predict_proba(x)[:, 1]

    def raw_scores(self, df: pd.DataFrame) -> np.ndarray:
        x = self.frame_.transform(df)
        return self.clf_.booster_.predict(x, raw_score=True)

    def pred_contrib(self, df: pd.DataFrame) -> np.ndarray:
        """TreeSHAP contributions. Last column is the bias term."""
        x = self.frame_.transform(df)
        return self.clf_.booster_.predict(x, pred_contrib=True)

    def explain(self, df: pd.DataFrame) -> list[list[dict]]:
        contrib = self.pred_contrib(df)[:, :-1]
        grouped, names = _group_sum(contrib, self.frame_.groups_)
        return _top_from_grouped(grouped, names, k=3)
