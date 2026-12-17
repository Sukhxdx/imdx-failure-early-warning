# IMDX failure early warning

Track 3 (AI / ML) internship assignment for Tecmotiv Solutions.

The goal is a warning, at job start, that an IMDX file-transfer job is likely to fail. This repository currently contains the project layout, the provided training data, and a reproducible exploratory data analysis. Modelling, calibration, the decision rule, drift checks, explanations, and the API are not built yet.

## Assumptions

- The only training data is the assignment file `train.csv` (40,000 jobs, 1 January to 30 June 2026). It lives in the repo at `data/raw/train.csv`. Scripts do not read a machine-specific path.
- Column roles follow `data/data_dictionary.md` and are encoded in `src/imdx/columns.py`.
- `actual_duration_s`, `retry_count`, `partial_bytes_transferred`, and `error_code` are known only after the job finishes. They stay in the training file so leakage can be measured later, and they are excluded from features.
- `job_id` is an identifier, not a feature.
- The stated failure rate is about 20% on purpose. This EDA does not resample.
- `hour_of_day` and `day_of_week` are kept even though they are derived from `job_start_ts`. Dropping one of them is a later modelling decision.
- `tenant_id` is allowed as an input because it is known at job start. Future jobs may come from unseen tenants, so a model should not depend on memorising tenant rates.
- Empty `error_code` means no error was recorded. It is still leakage.
- Python 3.11 is the interpreter this environment was checked with. The repo does not pin a local virtualenv path.

## Layout

```
data/data_dictionary.md     column definitions from the brief
data/raw/train.csv          provided training jobs
src/imdx/                   shared column roles and repo-relative paths
scripts/eda.py              exploratory data analysis
reports/eda/                tables and summary written by the EDA script
requirements.txt            pinned runtime for this stage
AI_USAGE_LOG.md             record of AI assistance
```

`scripts/` is used instead of a notebook so the same command regenerates the summary with no hidden kernel state.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/eda.py
```

Outputs:

- `reports/eda/overview.json` — row and column counts, duplicates, time span, target counts
- `reports/eda/missingness.csv` — dtypes, nulls, cardinality, column role
- `reports/eda/target_distribution.csv` — class counts and proportions
- `reports/eda/numeric_summary.csv` — describe() for numeric columns, tagged safe vs leakage
- `reports/eda/failure_rate_by_category.csv` — failure rate by category level, including tenant
- `reports/eda/summary.md` — short written readout

## Not done yet

Prioritised after this data pass, in the order the brief asks for them:

1. Leakage demonstration: one model trained with the post-completion columns, to show how good the leaked score looks.
2. Time-based and tenant-grouped validation, compared with a random split.
3. A trivial baseline, a tuned gradient-boosting model, and one further model, scored on expected cost and AUC.
4. Calibration (Brier, reliability, ECE) and a cost-derived alert threshold with an abstain / review rule.
5. `drift_report.py`, faithful feature contributions, `POST /predict`, and `make predict`.

No secrets belong in this repo. Do not commit `.env` files. The training CSV is the assignment file, not private customer data.
