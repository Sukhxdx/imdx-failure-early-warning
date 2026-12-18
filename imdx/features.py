"""Design matrices for the linear and tree models.

Hand-picked flags use fixed cuts. Quantile flags refit their cuts on the
training fold only, so the test fold does not choose the bins.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from imdx.config import CATEGORICAL, NUMERIC

FLAG_SPECS = (
    ("size_mb", "size_ge_1gb", "ge", 1024.0),
    ("queue_depth", "queue_gt_100", "gt", 100.0),
    ("concurrent_jobs", "concurrent_gt_15", "gt", 15.0),
    ("dest_latency_ms", "latency_ge_500", "ge", 500.0),
    ("hour_of_day", "hour_02_04", "in", (2, 3, 4)),
)

QUANTILE_COLS = ("size_mb", "queue_depth", "concurrent_jobs", "dest_latency_ms", "hour_of_day")


def _flag_column(df: pd.DataFrame, column: str, op: str, cut) -> np.ndarray:
    values = df[column]
    if op == "ge":
        return (values >= cut).to_numpy(dtype=float)
    if op == "gt":
        return (values > cut).to_numpy(dtype=float)
    if op == "in":
        return values.isin(list(cut)).to_numpy(dtype=float)
    raise ValueError(op)


class DesignMatrix:
    """One-hot categoricals, scaled numerics, optional threshold flags.

    Unseen categories become a row of zeros (handle_unknown = ignore).
    The abstain guard, not this matrix, decides whether that row is review.
    """

    def __init__(self, engineered: bool, use_tenant: bool, mode: str = "hand"):
        if mode not in ("hand", "quantile", "none"):
            raise ValueError(mode)
        self.engineered = engineered
        self.use_tenant = use_tenant
        self.mode = mode if engineered else "none"
        self.num_mean_: np.ndarray | None = None
        self.num_std_: np.ndarray | None = None
        self.levels_: dict[str, list[str]] | None = None
        self.quantile_edges_: dict[str, np.ndarray] | None = None
        self.feature_names_: list[str] | None = None
        self.groups_: list[str] | None = None

    def fit(self, df: pd.DataFrame) -> "DesignMatrix":
        num = df[list(NUMERIC)].to_numpy(dtype=float)
        self.num_mean_ = num.mean(axis=0)
        std = num.std(axis=0)
        std[std == 0] = 1.0
        self.num_std_ = std
        columns = list(CATEGORICAL)
        if self.use_tenant:
            columns.append("tenant_id")
        self.levels_ = {}
        for column in columns:
            self.levels_[column] = sorted(df[column].astype(str).unique().tolist())
        if self.mode == "quantile":
            self.quantile_edges_ = {}
            for column in QUANTILE_COLS:
                edges = np.quantile(df[column].to_numpy(dtype=float), [0.25, 0.5, 0.75])
                edges = np.unique(edges)
                self.quantile_edges_[column] = edges
        else:
            self.quantile_edges_ = None
        self.feature_names_, self.groups_ = self._names()
        return self

    def _names(self) -> tuple[list[str], list[str]]:
        names: list[str] = []
        groups: list[str] = []
        for column in NUMERIC:
            names.append(f"num__{column}")
            groups.append(column)
        if self.mode == "hand":
            for column, flag, _op, _cut in FLAG_SPECS:
                names.append(f"flag__{flag}")
                groups.append(column)
        elif self.mode == "quantile":
            for column, edges in self.quantile_edges_.items():
                for i in range(len(edges)):
                    names.append(f"qbin__{column}_{i}")
                    groups.append(column)
        for column, levels in self.levels_.items():
            for level in levels:
                names.append(f"oh__{column}={level}")
                groups.append(column)
        return names, groups

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.num_mean_ is None or self.levels_ is None or self.groups_ is None:
            raise RuntimeError("DesignMatrix.fit must be called first")
        num = df[list(NUMERIC)].to_numpy(dtype=float)
        scaled = (num - self.num_mean_) / self.num_std_
        parts = [scaled]
        if self.mode == "hand":
            flags = [
                _flag_column(df, column, op, cut) for column, _flag, op, cut in FLAG_SPECS
            ]
            parts.append(np.column_stack(flags))
        elif self.mode == "quantile":
            qparts = []
            for column in QUANTILE_COLS:
                edges = self.quantile_edges_[column]
                values = df[column].to_numpy(dtype=float)
                # One column per cut: 1 if the value is at or above that training quantile.
                for edge in edges:
                    qparts.append((values >= edge).astype(float))
            if qparts:
                parts.append(np.column_stack(qparts))
        for column, levels in self.levels_.items():
            raw = df[column].astype(str).to_numpy()
            index = {level: i for i, level in enumerate(levels)}
            coded = np.fromiter((index.get(v, -1) for v in raw), dtype=int, count=len(raw))
            oh = np.zeros((len(df), len(levels)), dtype=float)
            ok = coded >= 0
            oh[np.arange(len(df))[ok], coded[ok]] = 1.0
            parts.append(oh)
        return np.column_stack(parts)


class TreeFrame:
    """Numeric matrix for LightGBM. No tenant column.

    Categorical columns are integer codes. Unknown levels are -1.
    Threshold flags are included so the tree can split on the same cuts,
    but the tenant id is left out on purpose: a random split should not
    be able to memorise tenants through this model.
    """

    def __init__(self):
        self.cat_maps_: dict[str, dict[str, int]] | None = None
        self.feature_names_: list[str] | None = None
        self.groups_: list[str] | None = None
        self.categorical_index_: list[int] | None = None

    def fit(self, df: pd.DataFrame) -> "TreeFrame":
        self.cat_maps_ = {}
        for column in CATEGORICAL:
            levels = sorted(df[column].astype(str).unique().tolist())
            self.cat_maps_[column] = {level: i for i, level in enumerate(levels)}
        names = [f"num__{c}" for c in NUMERIC]
        groups = list(NUMERIC)
        for column, flag, _op, _cut in FLAG_SPECS:
            names.append(f"flag__{flag}")
            groups.append(column)
        cat_index = []
        for column in CATEGORICAL:
            cat_index.append(len(names))
            names.append(f"cat__{column}")
            groups.append(column)
        self.feature_names_ = names
        self.groups_ = groups
        self.categorical_index_ = cat_index
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.cat_maps_ is None:
            raise RuntimeError("TreeFrame.fit must be called first")
        parts = [df[list(NUMERIC)].to_numpy(dtype=float)]
        flags = [_flag_column(df, column, op, cut) for column, _flag, op, cut in FLAG_SPECS]
        parts.append(np.column_stack(flags))
        codes = []
        for column, mapping in self.cat_maps_.items():
            raw = df[column].astype(str).to_numpy()
            codes.append(np.fromiter((mapping.get(v, -1) for v in raw), dtype=float, count=len(raw)))
        parts.append(np.column_stack(codes))
        return np.column_stack(parts)
