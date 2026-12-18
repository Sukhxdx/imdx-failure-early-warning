"""Validation splits.

T  expanding-window months. Dev folds are Mar, Apr, May. June is the test.
G  5-fold GroupKFold on tenant_id.
TG train on 4/5 of tenants before 1 May, test the other 1/5 from 1 May on.
R  shuffled stratified 5-fold. This mixes tenants and dates. It is the
   comparison that looks too good, not the split we trust.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

from imdx.config import SEED


def _month_start(year: int, month: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=month, day=1, tz="UTC")


def expanding_month_folds(ts: pd.Series, months: list[tuple[int, int]]) -> list[tuple[np.ndarray, np.ndarray]]:
    values = pd.to_datetime(ts, utc=True)
    folds = []
    for year, month in months:
        start = _month_start(year, month)
        end = _month_start(year + (month == 12), 1 if month == 12 else month + 1)
        test_idx = np.flatnonzero((values >= start) & (values < end)).astype(int)
        train_idx = np.flatnonzero(values < start).astype(int)
        folds.append((train_idx, test_idx))
    return folds


def dev_time_folds(ts: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    return expanding_month_folds(ts, [(2026, 3), (2026, 4), (2026, 5)])


def june_split(ts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    values = pd.to_datetime(ts, utc=True)
    start = _month_start(2026, 6)
    test_idx = np.flatnonzero(values >= start).astype(int)
    train_idx = np.flatnonzero(values < start).astype(int)
    return train_idx, test_idx


def group_folds(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = GroupKFold(n_splits=5)
    return [
        (tr.astype(int), te.astype(int))
        for tr, te in splitter.split(df, df["failed"], df["tenant_id"].astype(str))
    ]


def random_folds(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return [
        (tr.astype(int), te.astype(int))
        for tr, te in splitter.split(df, df["failed"].astype(int))
    ]


def tenant_time_folds(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Five folds: held-out tenants, and only their jobs from 1 May onward.

    Training rows are the other tenants, and only jobs before 1 May.
    """
    tenants = np.array(sorted(df["tenant_id"].astype(str).unique()))
    rng = np.random.default_rng(SEED)
    order = rng.permutation(tenants)
    splits = np.array_split(order, 5)
    ts = pd.to_datetime(df["job_start_ts"], utc=True)
    may = _month_start(2026, 5)
    tenant = df["tenant_id"].astype(str).to_numpy()
    folds = []
    for held in splits:
        held_set = set(held.tolist())
        is_held = np.fromiter((t in held_set for t in tenant), dtype=bool, count=len(tenant))
        test_idx = np.flatnonzero(is_held & (ts >= may).to_numpy()).astype(int)
        train_idx = np.flatnonzero(~is_held & (ts < may).to_numpy()).astype(int)
        folds.append((train_idx, test_idx))
    return folds
