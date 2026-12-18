"""Population stability against the training distribution.

PSI uses add-one smoothing. Without it, a 60-level tenant column on a
short batch looks like a huge shift just because most tenants are absent
from that batch. Weeks used for the validation report are complete 7-day
windows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from imdx.config import CATEGORICAL, NUMERIC, PSI_MAJOR, PSI_MODERATE

DRIFT_CATEGORICAL = list(CATEGORICAL) + ["tenant_id"]
DRIFT_NUMERIC = list(NUMERIC)


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _smoothed_props(counts: np.ndarray, alpha: float) -> np.ndarray:
    smoothed = counts.astype(float) + alpha
    return smoothed / smoothed.sum()


def categorical_psi(reference, batch, alpha: float = 1.0) -> dict:
    ref = pd.Series(reference).astype(str)
    bat = pd.Series(batch).astype(str)
    levels = sorted(set(ref.tolist()) | set(bat.tolist()))
    ref_counts = ref.value_counts()
    bat_counts = bat.value_counts()
    expected = _smoothed_props(np.array([ref_counts.get(level, 0) for level in levels]), alpha)
    actual = _smoothed_props(np.array([bat_counts.get(level, 0) for level in levels]), alpha)
    unseen = sorted(set(bat.tolist()) - set(ref.tolist()))
    return {"psi": _psi(expected, actual), "unseen": unseen}


def numeric_psi(reference, batch, n_bins: int = 10, alpha: float = 1.0) -> float:
    ref = np.asarray(reference, dtype=float)
    bat = np.asarray(batch, dtype=float)
    ref = ref[np.isfinite(ref)]
    bat = bat[np.isfinite(bat)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        return 0.0
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    bat_counts, _ = np.histogram(bat, bins=edges)
    return _psi(_smoothed_props(ref_counts, alpha), _smoothed_props(bat_counts, alpha))


def psi_band(value: float) -> str:
    if value >= PSI_MAJOR:
        return "major"
    if value >= PSI_MODERATE:
        return "moderate"
    return "ok"


def compare_frame(reference: pd.DataFrame, batch: pd.DataFrame) -> list[dict]:
    rows = []
    for column in DRIFT_NUMERIC:
        value = numeric_psi(reference[column], batch[column])
        ks = ks_2samp(reference[column].to_numpy(dtype=float), batch[column].to_numpy(dtype=float))
        rows.append(
            {
                "feature": column,
                "kind": "numeric",
                "psi": value,
                "band": psi_band(value),
                "ks": float(ks.statistic),
                "ks_pvalue": float(ks.pvalue),
                "unseen": [],
            }
        )
    for column in DRIFT_CATEGORICAL:
        result = categorical_psi(reference[column], batch[column])
        rows.append(
            {
                "feature": column,
                "kind": "categorical",
                "psi": result["psi"],
                "band": psi_band(result["psi"]),
                "ks": None,
                "ks_pvalue": None,
                "unseen": result["unseen"],
            }
        )
    return rows


def complete_weeks(df: pd.DataFrame, start: str, n_weeks: int) -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    """Monday-start windows of 7 days. A window that is not fully covered is dropped."""
    ts = pd.to_datetime(df["job_start_ts"], utc=True)
    cursor = pd.Timestamp(start, tz="UTC")
    weeks = []
    dates = set(ts.dt.strftime("%Y-%m-%d").tolist())
    for _ in range(n_weeks):
        end = cursor + pd.Timedelta(days=7)
        covered = all((cursor + pd.Timedelta(days=i)).strftime("%Y-%m-%d") in dates for i in range(7))
        if covered:
            mask = (ts >= cursor) & (ts < end)
            weeks.append((cursor, df.loc[mask].copy()))
        cursor = end
    return weeks


def validation_week_report(df: pd.DataFrame) -> dict:
    """Reference = January–April. Score 8 complete weeks from 4 May through 28 June.

    4 May 2026 is a Monday. 29–30 June is a partial week and is not scored.
    """
    ts = pd.to_datetime(df["job_start_ts"], utc=True)
    reference = df.loc[ts < pd.Timestamp("2026-05-01", tz="UTC")].copy()
    weeks = complete_weeks(df, "2026-05-04", 8)
    week_rows = []
    for start, batch in weeks:
        compared = compare_frame(reference, batch)
        flagged = [row for row in compared if row["band"] != "ok" or row["unseen"]]
        week_rows.append(
            {
                "week_start": str(start.date()),
                "n": int(len(batch)),
                "max_psi": float(max(row["psi"] for row in compared)),
                "n_flagged": len(flagged),
                "flagged": flagged,
                "features": compared,
            }
        )
    return {
        "reference_n": int(len(reference)),
        "reference": "jobs with job_start_ts before 2026-05-01",
        "psi_moderate": PSI_MODERATE,
        "psi_major": PSI_MAJOR,
        "smoothing": "add-one on histogram and category counts",
        "weeks": week_rows,
    }


def shifted_batch_report(df: pd.DataFrame) -> dict:
    """A batch I changed on purpose, to check the report can fire.

    Sizes x3, latency x2.5, a new tenant, a new file type, and more quota warnings.
    """
    ts = pd.to_datetime(df["job_start_ts"], utc=True)
    reference = df.loc[ts < pd.Timestamp("2026-05-01", tz="UTC")].copy()
    batch = df.loc[(ts >= "2026-06-01") & (ts < "2026-06-08")].copy()
    batch["size_mb"] = batch["size_mb"] * 3.0
    batch["dest_latency_ms"] = batch["dest_latency_ms"] * 2.5
    batch["tenant_id"] = "tenant_999"
    batch["file_type"] = "avro"
    batch["quota_warning"] = 1
    compared = compare_frame(reference, batch)
    return {
        "n": int(len(batch)),
        "flagged": [row for row in compared if row["band"] != "ok" or row["unseen"]],
        "features": compared,
    }
