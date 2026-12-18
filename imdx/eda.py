"""Data checks that the model write-up quotes. Numbers are computed here."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from imdx.config import NUMERIC, SEED
from imdx.metrics import separation_auc


def _chi2(table: pd.DataFrame) -> dict:
    chi2, p, dof, _ = chi2_contingency(table)
    return {"chi2": float(chi2), "p": float(p), "dof": int(dof), "rows": int(table.shape[0])}


def _rate(mask, y) -> dict:
    mask = np.asarray(mask)
    return {"n": int(mask.sum()), "failure_rate": float(y[mask].mean()) if mask.any() else None}


def run_eda(df: pd.DataFrame) -> dict:
    y = df["failed"].to_numpy(dtype=int)
    ts = pd.to_datetime(df["job_start_ts"], utc=True)
    day = ts.dt.strftime("%Y-%m-%d")
    week = ts.dt.to_period("W-SUN").astype(str)
    month = ts.dt.strftime("%Y-%m")

    numeric_cols = list(NUMERIC) + ["chunk_size_mb", "quota_warning"]
    corr = df[numeric_cols].corr().to_numpy(dtype=float)
    corr_abs = np.abs(corr)
    np.fill_diagonal(corr_abs, 0.0)
    flat = corr_abs.argmax()
    i, j = divmod(int(flat), corr_abs.shape[1])
    # argmax on a matrix returns flat index only if it's a ndarray. Yes.

    tenant_rates = df.groupby(df["tenant_id"].astype(str), sort=False)["failed"].agg(["mean", "size"])
    noise = np.sqrt(tenant_rates["mean"] * (1 - tenant_rates["mean"]) / tenant_rates["size"])

    interaction = _tenant_month_interaction(df, month, y)

    calm = (
        (df["protocol"] != "sftp")
        & (df["quota_warning"] == 0)
        & (df["size_mb"] <= 1024)
        & (df["dest_latency_ms"] < 500)
        & (df["queue_depth"] <= 100)
        & (df["concurrent_jobs"] <= 15)
        & (~df["hour_of_day"].isin([2, 3, 4]))
        & (~df["file_type"].isin(["zip", "tar.gz"]))
    )

    ratio = df["partial_bytes_transferred"] / (df["size_mb"] * (2**20))
    wrong_ratio = df["partial_bytes_transferred"] / (df["size_mb"] * 1e6)
    error_present = df["error_code"].notna().to_numpy(dtype=float)

    slices = {
        "sftp": _rate(df["protocol"] == "sftp", y),
        "quota_warning_1": _rate(df["quota_warning"] == 1, y),
        "quota_warning_0": _rate(df["quota_warning"] == 0, y),
        "size_gt_5000": _rate(df["size_mb"] > 5000, y),
        "latency_500_1000": _rate((df["dest_latency_ms"] >= 500) & (df["dest_latency_ms"] < 1000), y),
        "queue_gt_100": _rate(df["queue_depth"] > 100, y),
        "queue_le_100": _rate(df["queue_depth"] <= 100, y),
        "concurrent_gt_15": _rate(df["concurrent_jobs"] > 15, y),
        "hour_02_04": _rate(df["hour_of_day"].isin([2, 3, 4]), y),
        "hour_other": _rate(~df["hour_of_day"].isin([2, 3, 4]), y),
        "zip": _rate(df["file_type"] == "zip", y),
        "tar_gz": _rate(df["file_type"] == "tar.gz", y),
    }

    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "failure_rate": float(y.mean()),
        "n_failures": int(y.sum()),
        "n_tenants": int(df["tenant_id"].nunique()),
        "min_ts": str(ts.min()),
        "max_ts": str(ts.max()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_job_id": int(df["job_id"].duplicated().sum()),
        "null_counts": {column: int(df[column].isna().sum()) for column in df.columns if df[column].isna().any()},
        "daily_chi2": _chi2(pd.crosstab(day, y)),
        "weekly_chi2": _chi2(pd.crosstab(week, y)),
        "tenant_chi2": _chi2(pd.crosstab(df["tenant_id"].astype(str), y)),
        "tenant_rate_sd": float(tenant_rates["mean"].std(ddof=1)),
        "tenant_rate_noise_sd": float(noise.mean()),
        "tenant_rate_min": float(tenant_rates["mean"].min()),
        "tenant_rate_max": float(tenant_rates["mean"].max()),
        "tenant_month_interaction": interaction,
        "max_abs_corr": float(corr_abs.max()),
        "max_abs_corr_pair": [numeric_cols[i], numeric_cols[j]],
        "size_cap_mb": float(df["size_mb"].max()),
        "n_at_size_cap": int((df["size_mb"] == df["size_mb"].max()).sum()),
        "calm_segment": _rate(calm.to_numpy(), y),
        "slices": slices,
        "separation": {
            "actual_duration_s": separation_auc(y, df["actual_duration_s"]),
            "retry_count": separation_auc(y, df["retry_count"]),
            "partial_bytes_transferred": separation_auc(y, df["partial_bytes_transferred"]),
            "partial_bytes_over_size_2_20": separation_auc(y, ratio),
            "partial_bytes_over_size_1e6": separation_auc(y, wrong_ratio),
            "error_code_present": separation_auc(y, error_present),
            "job_id_number": separation_auc(y, df["job_id"].str.replace("job_", "", regex=False).astype(float)),
        },
        "ratio_success_min": float(ratio[y == 0].min()),
        "ratio_success_max": float(ratio[y == 0].max()),
        "ratio_failure_max": float(ratio[y == 1].max()),
        "june_n": int((ts >= "2026-06-01").sum()),
        "june_failure_rate": float(y[ts >= "2026-06-01"].mean()),
    }


def _tenant_month_interaction(df: pd.DataFrame, month: pd.Series, y: np.ndarray) -> dict:
    """Likelihood-ratio test of tenant-by-month terms on top of tenant + month.

    Large C so the penalty does not decide the test. This asks whether the
    tenant gaps change across the six months, not whether tenants differ.
    """
    tenant = pd.get_dummies(df["tenant_id"].astype(str), drop_first=True)
    mon = pd.get_dummies(month, drop_first=True)
    additive = np.column_stack([tenant.to_numpy(dtype=float), mon.to_numpy(dtype=float)])
    # Interaction of each kept tenant column with each kept month column.
    interaction = np.einsum("ij,ik->ijk", tenant.to_numpy(dtype=float), mon.to_numpy(dtype=float))
    interaction = interaction.reshape(len(df), -1)
    full = np.column_stack([additive, interaction])
    clf_kwargs = dict(C=1e6, solver="lbfgs", max_iter=400, random_state=SEED)
    reduced_model = LogisticRegression(**clf_kwargs).fit(additive, y)
    full_model = LogisticRegression(**clf_kwargs).fit(full, y)
    # log_loss is the mean negative log-likelihood in nats.
    ll_reduced = -log_loss(y, reduced_model.predict_proba(additive), labels=[0, 1]) * len(y)
    ll_full = -log_loss(y, full_model.predict_proba(full), labels=[0, 1]) * len(y)
    stat = float(2 * (ll_full - ll_reduced))
    dof = int(interaction.shape[1])
    from scipy.stats import chi2

    p = float(chi2.sf(stat, dof)) if stat >= 0 else 1.0
    return {"lr_stat": stat, "dof": dof, "p": p}
