"""Abstain guard.

Review (decision -1) is for inputs the model was not shown how to judge.
It is not a third probability band. Under these costs a confident decision
is always cheaper in expectation than review, so the guard stays narrow.

Triggers:
1. missing or unparsable value
2. tenant not in the training rows (switchable)
3. unseen file_type, protocol, source, or region
4. unseen chunk size
5. a numeric feature outside the training min..max
6. hour_of_day or day_of_week disagrees with job_start_ts
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

NUMERIC_RANGE = ("size_mb", "concurrent_jobs", "queue_depth", "dest_latency_ms")
CATEGORIES = ("file_type", "protocol", "source", "region")


def abstain_on_unseen_tenant() -> bool:
    # Read at decision time so a process can change it without refitting.
    raw = os.environ.get("ABSTAIN_ON_UNSEEN_TENANT", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


class OODGuard:
    def __init__(self):
        self.tenants_: set[str] | None = None
        self.levels_: dict[str, set[str]] | None = None
        self.chunks_: set[str] | None = None
        self.ranges_: dict[str, tuple[float, float]] | None = None

    def fit(self, df: pd.DataFrame) -> "OODGuard":
        self.tenants_ = set(df["tenant_id"].astype(str).unique())
        self.levels_ = {
            column: set(df[column].astype(str).unique()) for column in CATEGORIES
        }
        self.chunks_ = set(df["chunk_size_mb"].astype(str).unique())
        self.ranges_ = {}
        for column in NUMERIC_RANGE:
            values = df[column].to_numpy(dtype=float)
            self.ranges_[column] = (float(np.min(values)), float(np.max(values)))
        return self

    def triggers(self, df: pd.DataFrame) -> list[list[str]]:
        if self.tenants_ is None or self.ranges_ is None or self.levels_ is None or self.chunks_ is None:
            raise RuntimeError("OODGuard.fit must be called first")
        n = len(df)
        found: list[list[str]] = [[] for _ in range(n)]

        ts = pd.to_datetime(df["job_start_ts"], utc=True, errors="coerce")
        required = [
            "tenant_id",
            "file_type",
            "protocol",
            "source",
            "region",
            "size_mb",
            "hour_of_day",
            "day_of_week",
            "concurrent_jobs",
            "queue_depth",
            "dest_latency_ms",
            "chunk_size_mb",
            "quota_warning",
        ]
        for column in required:
            missing = df[column].isna().to_numpy()
            if df[column].dtype == object or str(df[column].dtype) == "str":
                missing = missing | df[column].astype(str).str.strip().eq("").to_numpy()
            for i in np.flatnonzero(missing):
                found[i].append("missing_or_unparsable")
        for i in np.flatnonzero(ts.isna().to_numpy()):
            if "missing_or_unparsable" not in found[i]:
                found[i].append("missing_or_unparsable")

        if abstain_on_unseen_tenant():
            seen = self.tenants_
            for i, tenant in enumerate(df["tenant_id"].astype(str).tolist()):
                if tenant not in seen:
                    found[i].append("unseen_tenant")

        for column, levels in self.levels_.items():
            for i, value in enumerate(df[column].astype(str).tolist()):
                if value not in levels:
                    found[i].append("unseen_category")
                    break

        chunks = self.chunks_
        for i, value in enumerate(df["chunk_size_mb"].astype(str).tolist()):
            if value not in chunks:
                found[i].append("unseen_chunk")

        quota = pd.to_numeric(df["quota_warning"], errors="coerce")
        bad_quota = ~quota.isin([0, 1]) | quota.isna()
        for i in np.flatnonzero(bad_quota.to_numpy()):
            if "unseen_category" not in found[i]:
                found[i].append("unseen_category")

        for column, (low, high) in self.ranges_.items():
            values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
            bad = (~np.isfinite(values)) | (values < low) | (values > high)
            for i in np.flatnonzero(bad):
                if "out_of_range" not in found[i]:
                    found[i].append("out_of_range")

        hour = pd.to_numeric(df["hour_of_day"], errors="coerce")
        dow = pd.to_numeric(df["day_of_week"], errors="coerce")
        comparable = ts.notna() & hour.notna() & dow.notna()
        mismatch = comparable & (
            (ts.dt.hour.to_numpy() != hour.to_numpy())
            | (ts.dt.day_of_week.to_numpy() != dow.to_numpy())
        )
        # comparable is a Series; mismatch may be a Series.
        mismatch_idx = np.flatnonzero(np.asarray(mismatch).astype(bool))
        for i in mismatch_idx:
            found[i].append("time_inconsistent")

        # One row can trip several checks. Keep each trigger once, stable order.
        order = [
            "missing_or_unparsable",
            "unseen_tenant",
            "unseen_category",
            "unseen_chunk",
            "out_of_range",
            "time_inconsistent",
        ]
        cleaned = []
        for row in found:
            cleaned.append([name for name in order if name in set(row)])
        return cleaned

    def review_mask(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([len(row) > 0 for row in self.triggers(df)], dtype=bool)
