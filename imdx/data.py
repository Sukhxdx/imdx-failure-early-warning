"""Load the assignment training file. Paths stay inside the repository."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from imdx.config import TRAIN_CSV


def load_jobs(path: str | Path | None = None) -> pd.DataFrame:
    csv_path = Path(path) if path else TRAIN_CSV
    if not csv_path.is_file():
        raise FileNotFoundError(f"Could not find job file: {csv_path}")
    df = pd.read_csv(csv_path)
    df["job_start_ts"] = pd.to_datetime(df["job_start_ts"], utc=True, errors="coerce")
    return df.reset_index(drop=True)
