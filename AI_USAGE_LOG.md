# AI usage log

The coding assistant was used to read the brief, audit the columns, build the training pipeline, the API, the drift report, the tests, and the write-up. Figures in `decisions.md` are copied from `reports/results.md`, `reports/eda.md` and `reports/drift_validation_weeks.md` after `python -m imdx.train`.

## Wrong or incomplete

1. The first `ece()` returned 0 for a constant prediction, so the prior looked perfectly calibrated. `test_ece_is_zero_for_perfect_and_positive_for_wrong` catches that. A constant score now uses one bin, and ECE is the gap between that constant and the observed rate. June prior ECE is 0.0075.

2. The first leakage pass divided partial bytes by `size_mb * 1e6` and quoted raw AUCs around 0.403 and 0.000. An AUC of 0.000 is perfect separation pointed the other way, not a null result. The report uses `2**20` and also quotes max(AUC, 1-AUC). Successes sit on 1 only with `2**20` (minimum 0.999994). Scaling by `1e6` instead does not change the AUC.

3. The first drift report scored a 3-day stub as a week and skipped smoothing, so a 60-level tenant column looked like a huge shift. PSI uses add-one smoothing, and only complete 7-day weeks are scored. Those weeks have maximum PSI from 0.0253 to 0.0492 and no flags.

The hand-picked flag cuts were taken from EDA on all six months without being called a peek. That is disclosed in `decisions.md`. Dev AUC is 0.6283 for those cuts and 0.6158 for quantile bins fit inside each training fold.

## What I asked for

Read the brief and plan the work. EDA, including leakage and traps. The training pipeline and the three comparisons. The API. The drift report. Tests. The write-up.
