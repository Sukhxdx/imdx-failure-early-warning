"""Column roles for the IMDX failure task.

The data dictionary is the source of truth. Columns that exist only after a
job finishes are leakage if used to predict failure at job start.
"""

TARGET = "failed"

# Present at job start, but an identifier rather than a model feature.
IDENTIFIER_COLUMNS = ["job_id"]

# Known when the job is submitted. Safe to use as model inputs.
SAFE_FEATURE_COLUMNS = [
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

# Observed only after the job completes. Must not be used as features.
LEAKAGE_COLUMNS = [
    "actual_duration_s",
    "retry_count",
    "partial_bytes_transferred",
    "error_code",
]

EXPECTED_COLUMNS = (
    IDENTIFIER_COLUMNS + SAFE_FEATURE_COLUMNS + LEAKAGE_COLUMNS + [TARGET]
)
