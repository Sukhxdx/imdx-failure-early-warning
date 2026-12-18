"""Constants for the IMDX failure early-warning model.

Costs and the alert threshold are part of the decision, not tuning knobs.
"""

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data" / "train.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "model.joblib"
REPORT_DIR = ROOT / "reports"

# Per job. Missed failure, false alarm, human review.
C_FN = 20.0
C_FP = 2.0
C_REVIEW = 4.0

# Alert when calibrated P(fail) > C_FP / (C_FP + C_FN).
# Derived in decisions.md: a confident alert beats "ok" when p > 2/22.
THRESHOLD = C_FP / (C_FP + C_FN)

# Columns that exist in train.csv but are not known when the job starts.
# One sentence each: why it cannot be a feature.
LEAKY = {
    "actual_duration_s": "The job's runtime is observed only after the transfer finishes.",
    "retry_count": "Retries happen during the job, so the count is not known at start.",
    "partial_bytes_transferred": "Bytes moved are known only after the transfer has run.",
    "error_code": "An error code is written after the job fails, and it is empty on every success.",
}

IDENTIFIER = "job_id"
TARGET = "failed"

# Known at job start. job_id is known too, but it is an identifier, not a feature.
SAFE_COLUMNS = [
    "job_id",
    "tenant_id",
    "file_type",
    "size_mb",
    "protocol",
    "source",
    "region",
    "job_start_ts",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "quota_warning",
]

NUMERIC = [
    "size_mb",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
]
CATEGORICAL = ["file_type", "protocol", "source", "region", "chunk_size_mb", "quota_warning"]

# Hand-picked cuts from the six-month EDA. Using the full sample to choose
# them is a mild peek; train.py compares these with quantile bins fit
# inside each training fold.
HAND_FLAGS = (
    ("size_mb", "size_ge_1gb", lambda s: s >= 1024.0),
    ("queue_depth", "queue_gt_100", lambda s: s > 100.0),
    ("concurrent_jobs", "concurrent_gt_15", lambda s: s > 15.0),
    ("dest_latency_ms", "latency_ge_500", lambda s: s >= 500.0),
    ("hour_of_day", "hour_02_04", lambda s: s.isin([2, 3, 4])),
)

# Drift flags. Standard PSI bands.
PSI_MODERATE = 0.10
PSI_MAJOR = 0.25
