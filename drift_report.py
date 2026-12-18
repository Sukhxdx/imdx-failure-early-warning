"""Compare a batch of jobs with the training distribution.

    python drift_report.py --weeks
    python drift_report.py --reference data/train.csv --batch batch.csv --out reports/drift_batch.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from imdx.data import load_jobs
from imdx.drift import compare_frame, validation_week_report
from imdx.train import _drift_md


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drift report for IMDX jobs")
    parser.add_argument("--weeks", action="store_true", help="score the May-June validation weeks")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--batch", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    if args.weeks:
        df = load_jobs(args.reference)
        report = validation_week_report(df)
        text = _drift_md({"weeks": report, "shifted": {"n": 0, "flagged": []}})
        # The training command writes the shifted-batch section. This flag
        # rewrites the week table from the same code path.
        out = Path(args.out) if args.out else Path("reports/drift_validation_weeks.md")
        # Keep the shifted section if a previous full report is not requested.
        # Callers of --weeks want the week table. Include the shifted check too,
        # so this target matches the training report.
        from imdx.drift import shifted_batch_report

        shifted = shifted_batch_report(df)
        text = _drift_md({"weeks": report, "shifted": {"n": shifted["n"], "flagged": shifted["flagged"]}})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
        return

    if not args.batch:
        raise SystemExit("pass --weeks or --batch")
    reference = load_jobs(args.reference)
    batch = load_jobs(args.batch)
    rows = compare_frame(reference, batch)
    text = json.dumps(rows, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
