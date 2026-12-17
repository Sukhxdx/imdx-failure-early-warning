#!/usr/bin/env python3
"""Exploratory data analysis for IMDX train.csv.

Checks shape, dtypes, missing values, duplicates, target balance, and
summary statistics. Writes tables under reports/eda/.

Paths are resolved from the repository root. Nothing in this script
points at a local machine path or a private data source.

Usage (from the repository root, after installing requirements):

    python scripts/eda.py
    python scripts/eda.py --data data/raw/train.csv --out reports/eda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imdx.columns import (  # noqa: E402
    EXPECTED_COLUMNS,
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    SAFE_FEATURE_COLUMNS,
    TARGET,
)
from imdx.paths import default_eda_dir, default_train_csv  # noqa: E402

SAFE_NUMERIC = [
    "size_mb",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "quota_warning",
]
LEAKAGE_NUMERIC = [
    "actual_duration_s",
    "retry_count",
    "partial_bytes_transferred",
]
LOW_CARDINALITY = [
    "file_type",
    "protocol",
    "source",
    "region",
    "chunk_size_mb",
    "quota_warning",
    "hour_of_day",
    "day_of_week",
]


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def load_frame(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Training file not found: {path}. "
            "Place train.csv at data/raw/train.csv or pass --data."
        )
    return pd.read_csv(path)


def missingness(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    for column in df.columns:
        nulls = int(df[column].isna().sum())
        rows.append(
            {
                "column": column,
                "dtype": str(df[column].dtype),
                "null_count": nulls,
                "null_pct": round(100.0 * nulls / n, 4) if n else None,
                "nunique": int(df[column].nunique(dropna=True)),
                "role": _role(column),
            }
        )
    return pd.DataFrame(rows)


def _role(column: str) -> str:
    if column == TARGET:
        return "target"
    if column in IDENTIFIER_COLUMNS:
        return "identifier"
    if column in LEAKAGE_COLUMNS:
        return "leakage_post_completion"
    if column in SAFE_FEATURE_COLUMNS:
        return "known_at_job_start"
    return "unexpected"


def numeric_summary(df: pd.DataFrame, columns: list[str], role: str) -> pd.DataFrame:
    present = [c for c in columns if c in df.columns]
    described = df[present].describe().T
    described.insert(0, "column", described.index)
    described.insert(1, "role", role)
    described = described.reset_index(drop=True)
    return described


def target_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[TARGET].value_counts(dropna=False).rename("count")
    out = counts.to_frame()
    out["proportion"] = out["count"] / len(df)
    out.index.name = TARGET
    return out.reset_index()


def failure_rates(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for column in LOW_CARDINALITY + ["tenant_id"]:
        grouped = (
            df.groupby(column, dropna=False)[TARGET]
            .agg(jobs="size", failures="sum", failure_rate="mean")
            .reset_index()
            .rename(columns={column: "level"})
        )
        grouped.insert(0, "column", column)
        frames.append(grouped)
    out = pd.concat(frames, ignore_index=True)
    out["failure_rate"] = out["failure_rate"].round(6)
    return out.sort_values(["column", "jobs"], ascending=[True, False])


def time_checks(df: pd.DataFrame) -> dict:
    parsed = pd.to_datetime(df["job_start_ts"], errors="coerce", utc=True)
    unparsed = int(parsed.isna().sum())
    hour_mismatch = int((parsed.dt.hour != df["hour_of_day"]).sum())
    # Dictionary: 0 = Monday … 6 = Sunday, which matches pandas dayofweek.
    dow_mismatch = int((parsed.dt.day_of_week != df["day_of_week"]).sum())
    return {
        "rows": int(len(df)),
        "unparsed_timestamps": unparsed,
        "min_timestamp_utc": None if unparsed == len(df) else str(parsed.min()),
        "max_timestamp_utc": None if unparsed == len(df) else str(parsed.max()),
        "hour_of_day_mismatches": hour_mismatch,
        "day_of_week_mismatches": dow_mismatch,
        "n_tenants": int(df["tenant_id"].nunique()),
    }


def schema_report(df: pd.DataFrame) -> dict:
    actual = list(df.columns)
    expected = list(EXPECTED_COLUMNS)
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": actual,
        "missing_expected_columns": sorted(set(expected) - set(actual)),
        "unexpected_columns": [c for c in actual if c not in set(expected)],
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_job_id": int(df["job_id"].duplicated().sum()) if "job_id" in df else None,
    }


def error_code_alignment(df: pd.DataFrame) -> dict:
    """Empty error_code is not a feature. Check whether it simply restates the label."""
    missing = df["error_code"].isna()
    failed = df[TARGET] == 1
    return {
        "null_error_code": int(missing.sum()),
        "successes": int((~failed).sum()),
        "failures_with_no_code": int((failed & missing).sum()),
        "successes_with_a_code": int((~failed & ~missing).sum()),
    }


def write_summary(
    path: Path,
    schema: dict,
    missing: pd.DataFrame,
    target: pd.DataFrame,
    time_info: dict,
    rates: pd.DataFrame,
    error_info: dict,
) -> None:
    fail_row = target.loc[target[TARGET] == 1]
    fail_rate = float(fail_row["proportion"].iloc[0]) if len(fail_row) else float("nan")
    lines = [
        "# EDA summary — IMDX train.csv",
        "",
        "Generated by `scripts/eda.py`. Re-run the script to refresh these numbers.",
        "",
        "## Shape",
        "",
        f"- Rows: {schema['n_rows']}",
        f"- Columns: {schema['n_columns']}",
        f"- Missing expected columns: {schema['missing_expected_columns'] or 'none'}",
        f"- Unexpected columns: {schema['unexpected_columns'] or 'none'}",
        "",
        "## Duplicates",
        "",
        f"- Duplicate rows: {schema['duplicate_rows']}",
        f"- Duplicate `job_id`: {schema['duplicate_job_id']}",
        "",
        "## Target (`failed`)",
        "",
        "The dictionary states the failure rate is about 20% and that this is intentional.",
        "This pass does not resample.",
        "",
        "```",
        target.to_string(index=False),
        "```",
        "",
        f"- Observed failure rate: {fail_rate:.4f}",
        "",
        "## Missing values",
        "",
        "Pandas reads empty CSV fields as null. In this file that shows up on `error_code`,",
        "which the dictionary describes as empty when the job did not record an error.",
        "Those nulls are treated as 'no error code', not as a feature to impute.",
        "`error_code` is leakage either way: it is known only after the job finishes.",
        "",
        f"- Null `error_code` rows: {error_info['null_error_code']}",
        f"- Successful jobs: {error_info['successes']}",
        f"- Failures with no error code: {error_info['failures_with_no_code']}",
        f"- Successes that still have an error code: {error_info['successes_with_a_code']}",
        "",
        "On this file, a missing `error_code` lines up exactly with success.",
        "That is why the column must not be used as a feature: it restates the label after the job is over.",
        "",
        "```",
        missing.loc[missing["null_count"] > 0, ["column", "null_count", "null_pct", "role"]].to_string(
            index=False
        )
        if (missing["null_count"] > 0).any()
        else "No nulls.",
        "```",
        "",
        "## Time span and derived fields",
        "",
        f"- Min timestamp (UTC): {time_info['min_timestamp_utc']}",
        f"- Max timestamp (UTC): {time_info['max_timestamp_utc']}",
        f"- Unparsed timestamps: {time_info['unparsed_timestamps']}",
        f"- `hour_of_day` mismatches vs timestamp: {time_info['hour_of_day_mismatches']}",
        f"- `day_of_week` mismatches vs timestamp (Monday=0): {time_info['day_of_week_mismatches']}",
        f"- Distinct tenants: {time_info['n_tenants']}",
        "",
        "## Failure rate by known-at-start category",
        "",
        "Full table: `failure_rate_by_category.csv` (includes every tenant).",
        "Highlights below are the lowest-cardinality fields, sorted by failure rate.",
        "",
    ]
    highlight = rates[rates["column"].isin(["file_type", "protocol", "source", "region", "quota_warning"])]
    for column, group in highlight.groupby("column", sort=True):
        lines.append(f"### {column}")
        lines.append("")
        lines.append("```")
        lines.append(
            group.sort_values("failure_rate", ascending=False)[
                ["level", "jobs", "failures", "failure_rate"]
            ].to_string(index=False)
        )
        lines.append("```")
        lines.append("")
    lines.extend(
        [
            "## Column roles used from here on",
            "",
            "Known at job start (candidate features):",
            "",
            ", ".join(f"`{c}`" for c in SAFE_FEATURE_COLUMNS),
            "",
            "Identifier, not a feature:",
            "",
            ", ".join(f"`{c}`" for c in IDENTIFIER_COLUMNS),
            "",
            "Post-completion leakage (present in train.csv, excluded from features):",
            "",
            ", ".join(f"`{c}`" for c in LEAKAGE_COLUMNS),
            "",
            "Target:",
            "",
            f"`{TARGET}`",
            "",
            "## Assumptions",
            "",
            "- `job_id` is unique and is not a predictive feature.",
            "- Empty `error_code` means no error was recorded. It is still excluded as leakage.",
            "- `hour_of_day` and `day_of_week` are kept for now even though they are derived from `job_start_ts`. The dictionary lists both as known at job start. Whether to drop one is a modelling choice, not an EDA exclusion.",
            "- `tenant_id` is known at job start, so it is not leakage. It is high-cardinality and future data may contain unseen tenants, so a later model should not rely on memorising tenant failure rates.",
            "- No rows were dropped and the target was not rebalanced.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(data_path: Path, out_dir: Path) -> None:
    df = load_frame(data_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    schema = schema_report(df)
    missing = missingness(df)
    target = target_distribution(df)
    time_info = time_checks(df)
    numeric = pd.concat(
        [
            numeric_summary(df, SAFE_NUMERIC, "known_at_job_start"),
            numeric_summary(df, LEAKAGE_NUMERIC, "leakage_post_completion"),
        ],
        ignore_index=True,
    )
    rates = failure_rates(df)
    error_info = error_code_alignment(df)

    missing.to_csv(out_dir / "missingness.csv", index=False)
    target.to_csv(out_dir / "target_distribution.csv", index=False)
    numeric.to_csv(out_dir / "numeric_summary.csv", index=False)
    rates.to_csv(out_dir / "failure_rate_by_category.csv", index=False)
    write_summary(out_dir / "summary.md", schema, missing, target, time_info, rates, error_info)

    label_counts = df[TARGET].value_counts(dropna=False)
    overview = {
        "data_path": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
        "schema": schema,
        "time": time_info,
        "target_counts": {str(int(k)): int(v) for k, v in label_counts.items()},
        "error_code_alignment": error_info,
        "null_columns": missing.loc[missing["null_count"] > 0, "column"].tolist(),
    }
    (out_dir / "overview.json").write_text(
        json.dumps(_jsonable(overview), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote EDA outputs to {out_dir.relative_to(ROOT)}")
    print(
        f"rows={schema['n_rows']} cols={schema['n_columns']} "
        f"dup_rows={schema['duplicate_rows']} dup_job_id={schema['duplicate_job_id']} "
        f"failure_rate={float(target.loc[target[TARGET] == 1, 'proportion'].iloc[0]):.4f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EDA for IMDX train.csv")
    parser.add_argument("--data", type=Path, default=default_train_csv())
    parser.add_argument("--out", type=Path, default=default_eda_dir())
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.data, args.out)
