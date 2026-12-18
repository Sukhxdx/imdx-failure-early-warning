"""Checks that do not need the full training run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from imdx.config import C_FN, C_FP, THRESHOLD
from imdx.drift import categorical_psi, complete_weeks
from imdx.metrics import ece
from imdx.models import LinearFailModel, TreeFailModel
from imdx.ood import OODGuard


def _jobs(n=60, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hour = np.full(n, 10)
    # 2026-03-02 10:00 UTC. day_of_week is taken from that timestamp (Monday = 0).
    stamp = pd.Timestamp("2026-03-02 10:00:00", tz="UTC")
    size = rng.uniform(1, 100, n)
    quota = rng.integers(0, 2, n)
    failed = ((size > 60) | (quota == 1)).astype(int)
    # Keep both classes.
    failed[0] = 0
    failed[1] = 1
    return pd.DataFrame(
        {
            "job_id": [f"job_{i:03d}" for i in range(n)],
            "tenant_id": np.where(rng.random(n) > 0.5, "tenant_a", "tenant_b"),
            "file_type": np.where(rng.random(n) > 0.5, "csv", "json"),
            "size_mb": size,
            "protocol": "https",
            "source": "api",
            "region": "eu-west-1",
            "job_start_ts": stamp.strftime("%Y-%m-%d %H:%M:%S"),
            "hour_of_day": hour,
            "day_of_week": int(stamp.day_of_week),
            "concurrent_jobs": rng.integers(0, 10, n),
            "queue_depth": rng.integers(0, 40, n),
            "dest_latency_ms": rng.integers(10, 80, n),
            "chunk_size_mb": 8,
            "quota_warning": quota,
            "failed": failed,
        }
    )


def test_threshold_matches_the_cost_ratio():
    assert THRESHOLD == pytest.approx(C_FP / (C_FP + C_FN))
    assert THRESHOLD == pytest.approx(2 / 22)


def test_ece_is_zero_for_perfect_and_positive_for_wrong():
    y = np.array([0, 0, 1, 1, 0, 1])
    assert ece(y, y.astype(float)) == pytest.approx(0.0, abs=1e-9)
    assert ece(y, 1.0 - y) > 0.5
    # A constant score must not report ECE 0 unless the constant matches the rate.
    y_const = np.array([0, 0, 0, 1])
    p_const = np.full(4, 0.2)
    assert ece(y_const, p_const) == pytest.approx(abs(0.2 - 0.25))


def test_linear_contributions_add_up_to_the_logit():
    df = _jobs()
    model = LinearFailModel(C=0.03, engineered=True, use_tenant=True).fit(df, df["failed"].to_numpy())
    column, _grouped, _names = model.contributions(df)
    logit = model.logits(df)
    rebuilt = model.base_logit() + column.sum(axis=1)
    assert np.allclose(rebuilt, logit, atol=1e-6)


def test_tree_pred_contrib_matches_raw_score():
    df = _jobs()
    model = TreeFailModel(
        {"n_estimators": 15, "num_leaves": 4, "min_child_samples": 5, "learning_rate": 0.1}
    ).fit(df, df["failed"].to_numpy())
    assert np.allclose(model.pred_contrib(df).sum(axis=1), model.raw_scores(df), atol=1e-5)


def test_guard_flags_the_six_triggers():
    df = _jobs()
    guard = OODGuard().fit(df)
    odd = df.iloc[:4].copy()
    odd.loc[odd.index[0], "tenant_id"] = "tenant_999"
    odd.loc[odd.index[1], "file_type"] = "avro"
    odd.loc[odd.index[1], "chunk_size_mb"] = 7
    odd.loc[odd.index[2], "size_mb"] = 9_000_000
    odd.loc[odd.index[3], "hour_of_day"] = 1
    reasons = guard.triggers(odd)
    assert "unseen_tenant" in reasons[0]
    assert "unseen_category" in reasons[1]
    assert "unseen_chunk" in reasons[1]
    assert "out_of_range" in reasons[2]
    assert "time_inconsistent" in reasons[3]
    # A later date with a matching hour and weekday is not, by itself, a review.
    later_ts = pd.Timestamp("2026-07-13 10:00:00", tz="UTC")
    later = df.iloc[:1].copy()
    later["job_start_ts"] = later_ts.strftime("%Y-%m-%d %H:%M:%S")
    later["hour_of_day"] = int(later_ts.hour)
    later["day_of_week"] = int(later_ts.day_of_week)
    assert guard.triggers(later)[0] == []


def test_missing_value_is_review():
    df = _jobs()
    guard = OODGuard().fit(df)
    row = df.iloc[:1].copy()
    row["queue_depth"] = np.nan
    assert "missing_or_unparsable" in guard.triggers(row)[0]


def test_smoothed_psi_is_calmer_than_raw_on_a_short_batch():
    rng = np.random.default_rng(0)
    levels = [f"tenant_{i:03d}" for i in range(60)]
    reference = rng.choice(levels, size=4000)
    batch = rng.choice(levels, size=40)
    raw = categorical_psi(reference, batch, alpha=1e-6)["psi"]
    smooth = categorical_psi(reference, batch, alpha=1.0)["psi"]
    assert smooth < raw


def test_complete_weeks_drop_a_partial_window():
    days = pd.date_range("2026-05-04", periods=3, freq="D", tz="UTC")
    rows = []
    for day in days:
        rows.append(
            {
                "job_start_ts": day + pd.Timedelta(hours=10),
                "size_mb": 1.0,
            }
        )
    short = pd.DataFrame(rows)
    assert complete_weeks(short, "2026-05-04", 1) == []

    full_days = pd.date_range("2026-05-04", periods=7, freq="D", tz="UTC")
    full = pd.DataFrame({"job_start_ts": full_days + pd.Timedelta(hours=1), "size_mb": 1.0})
    weeks = complete_weeks(full, "2026-05-04", 1)
    assert len(weeks) == 1
    assert len(weeks[0][1]) == 7


def test_partial_ratio_uses_binary_megabytes():
    from pathlib import Path

    path = Path("data/train.csv")
    if not path.is_file():
        pytest.skip("training file not in this checkout")
    df = pd.read_csv(path)
    y = df["failed"].to_numpy()
    ratio = df["partial_bytes_transferred"] / (df["size_mb"] * (2**20))
    wrong = df["partial_bytes_transferred"] / (df["size_mb"] * 1e6)
    assert ratio[y == 0].min() > 0.999
    assert ratio[y == 1].max() < 0.91
    assert ratio[y == 0].min() > ratio[y == 1].max()
    # 2**20 / 1e6 is about 1.049, so the wrong divisor does not land on 1.
    assert wrong[y == 0].min() > 1.04
