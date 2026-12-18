"""Write job_id, p_fail, decision for a file of jobs known at start.

Usage: python -m imdx.predict_cli --input future.csv --output pred.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from imdx.config import SAFE_COLUMNS
from imdx.predictor import Predictor


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score jobs known at start")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=None)
    args = parser.parse_args(argv)

    frame = pd.read_csv(args.input)
    missing = [column for column in SAFE_COLUMNS if column not in frame.columns]
    if missing:
        raise SystemExit(f"input is missing columns: {missing}")
    # Keep the file's row order. Do not sort.
    scored = Predictor.load(args.model).score_frame(frame)
    out = scored[["job_id", "p_fail", "decision"]]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
