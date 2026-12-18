# Decisions

The champion is logistic regression on features known at job start (`logreg_eng`, C=0.03, no calibrator). On the June holdout it ranks failures better than chance (AUC 0.6316) and it does not beat "alert everyone". Its mean cost is 1.6049 per job against 1.6034 for alerting every job. The bootstrap interval on that gap includes zero. I am not going to describe that as a win.

June was not used to choose the model, the penalty, the tree settings, or the calibrator. The served model is the January–May fit, version `imdx-failwarn-logreg_eng-7832ebc4`.

## Q1. What did I exclude, and what does leakage do?

I excluded four columns because they are not known when the job starts. The sentences are the ones in `imdx/config.py`:

- `actual_duration_s`: the job's runtime is observed only after the transfer finishes.
- `retry_count`: retries happen during the job, so the count is not known at start.
- `partial_bytes_transferred`: bytes moved are known only after the transfer has run.
- `error_code`: an error code is written after the job fails, and it is empty on every success.

`job_id` is known at start, but it is an identifier. As a number it has AUC 0.4983, so I do not use it as a feature.

The least obvious leak is `partial_bytes_transferred`. On its own the raw AUC is 0.4026 (separation 0.5974), which looks weak. Dividing by the declared size in bytes, `partial_bytes_transferred / (size_mb * 2**20)`, separates the classes completely: successes run from 0.999994 to 1.000000 and the failure maximum is 0.899962. A raw AUC of 0.0000 on that ratio is perfect separation in the success direction, not "no signal". `retry_count` and "error code present" each have separation 1.0000 by themselves. `actual_duration_s` has separation 0.9181.

I trained a LightGBM once on the safe features and once with the four leaky columns added, both with a shuffled 5-fold split. Clean features: AUC 0.6212, Brier 0.1575, cost 1.5911 per job. Leaky columns: AUC 1.0000, Brier 0.0000, cost 0.0000. The same leaky set, trained before June and scored on June, is also AUC 1.0000. That score is not a model of failure. It is a readout of fields that already say the job failed.

## Q2. Why is a random split the wrong compliment?

Failures are not clustered in time. A day-by-failure chi-square is 178.96 on 180 degrees of freedom, p 0.5079. By week, p 0.5727. Tenant-by-month interaction p 0.4850. The structure that is real is a static tenant gap: tenant-by-failure p 1.4152e-23, tenant rates from 0.1507 to 0.2812, standard deviation 0.0315 against 0.0156 expected from binomial noise.

A random split therefore mostly flatters me by letting the same tenants appear on both sides. For `logreg_eng` the AUC gaps (random minus the realistic scheme, same rows, 95% bootstrap interval) are:

| comparison | gap |
|---|---|
| random minus group-by-tenant | 0.0091 [0.0064, 0.0118] |
| random minus tenant-and-time | 0.0081 [0.0034, 0.0129] |
| random minus March–May time folds | 0.0018 [-0.0006, 0.0040] |

About 0.01 AUC, and the time-only gap is compatible with zero. LightGBM, which I fit without `tenant_id`, has gaps 0.0010 [-0.0001, 0.0021], 0.0011 [-0.0015, 0.0038] and 0.0009 [-0.0015, 0.0034]. Those intervals include zero.

Scheme AUCs for `logreg_eng`: random 0.6324 (0.6266 on May–June rows, 0.6301 on March–May rows), time-dev 0.6283, group 0.6234, tenant-and-time 0.6184, June 0.6316.

Expected cost does not move with the split, because every scheme alerts almost everyone. Random cost 1.5903 against alert-all 1.5911. Tenant-and-time cost 1.5953 against alert-all 1.5953.

A random split is still the wrong test when the numbers are close. It cannot show an unseen tenant, it mixes dates, and it cannot show drift. The tenant-and-time scheme is the one that looks like next month.

## Q3. Where does the threshold come from?

An alert costs 2 when the job actually succeeds, and 0 when it fails. Saying the job is fine costs 20 when it fails, and 0 when it succeeds. Alerting is the cheaper confident action when

(1 - p) * 2 < p * 20

2 - 2p < 20p

2 < 22p

p > 2/22 = 0.0909

If the false-alarm cost doubles to 4:

(1 - p) * 4 < p * 20

4 < 24p

p > 4/24 = 0.1667

On June, that change drops the champion's alert share from 0.9991 to 0.6316. Cost goes from 1.6049 to 2.8616, against an alert-everything cost of 3.2069 at the new false-alarm price. The gap is -0.3452 per job, interval -0.4592 to -0.2266. So a higher false-alarm cost is where the ranking starts to pay. At the brief's costs, it does not.

This cut is only valid if p is a probability. I checked that before using it. See Q4's calibration note and the calibration section below.

## Q4. When do I abstain, and is it worth it?

A row is review (decision -1) if any of these is true. The guard is fit on January–May, the same rows as the served model.

1. A required value is missing or cannot be parsed.
2. `tenant_id` was not in those training rows. `ABSTAIN_ON_UNSEEN_TENANT` defaults to on and can be set to 0.
3. `file_type`, `protocol`, `source`, `region`, or `quota_warning` is a level the training rows did not have.
4. `chunk_size_mb` is not one of the training chunk sizes.
5. `size_mb`, `concurrent_jobs`, `queue_depth`, or `dest_latency_ms` is outside the training minimum and maximum.
6. `hour_of_day` or `day_of_week` does not match `job_start_ts`. I treat the timestamp as UTC.

On June that flags 1 of 6743 rows (0.0148%), and the only trigger is `out_of_range`. Cost with the guard is 1.6052, against 1.6049 without it. Switching the unseen-tenant rule off does not change June, because June had no new tenant: the cost stays 1.6052.

I do not abstain just because p is uncertain. At p* = 2/22 the better confident action has expected cost 20/11 ≈ 1.818. Review costs 4, which is more. The difference is 4 - 20/11 = 24/11 ≈ 2.182 per job against the better confident call. Review is a safety behaviour for inputs the model has no business scoring, not a third band of the cost matrix. I kept the triggers narrow, I measured the June cost, and I left the unseen-tenant rule switchable. That is a judgement call. The brief asks for it, and the cost of obeying it on a truly new tenant is about 2.18 per such job, not a free option.

## Q5. What change in the future would hurt, and what would I watch?

The dangerous change is the failure rate, or the size of the effects, not a small shift in the mix of file types. p* = 0.0909 sits about 2.2 times below the overall failure rate of 0.20447. The calmest slice I could build still fails at 0.1102 (n=8300): not sftp, no quota warning, size at most 1024 MB, latency under 500 ms, queue at most 100, concurrent jobs at most 15, hour outside 02–04, and not zip or tar.gz. Nothing I can carve out of this file sits under the threshold. If the platform gets safer than about 9% failures, this model has never seen a "leave it alone" region and will keep alerting. I would not know from covariates alone.

Next in line: a new tenant or category, which the guard sends to review, and sizes or latencies past the training range. The training maximum size is 50000 MB, and 116 rows sit exactly on that cap, so the cap itself is suspicious.

I would run `drift_report.py` every week. PSI at least 0.10 is moderate and at least 0.25 is major, with a KS check and a list of unseen levels. On the eight complete weeks from 4 May to 28 June, against a January–April reference, no feature was flagged. The weekly maximum PSI ran from 0.0253 to 0.0492. A batch I spoiled on purpose (sizes ×3, latency ×2.5, tenant_999, file type avro, quota warnings forced on) was flagged: latency major (PSI 0.4719), file type and tenant unseen, quota PSI 8.9726.

Once labels arrive I would also watch the realised failure rate against the mean predicted p, the reliability curve, ECE against the June noise floor (mean 0.0117, 95th percentile 0.0160, 200 draws), and alert precision. With an alert share of 0.9991, precision cannot be much other than the base rate (June failure rate 0.19828).

## Q6. What can this dataset not tell me?

It cannot tell me that sftp or a quota warning causes failures. It cannot tell me that an alert prevents a failure. The costs 2, 4 and 20 are assumptions, not measured losses. Six months cannot show a yearly season. `error_code` would describe the cause, and it is a leak, so I cannot use it at decision time. Failures are not clustered in time (day p 0.5079, week p 0.5727), so a real outage that takes down an hour of jobs is not in this file. Tenant gaps look fixed across months (interaction p 0.4850); I do not have a richer tenant history. The numeric inputs are almost uncorrelated (maximum absolute correlation 0.0108, `hour_of_day` vs `quota_warning`), which is what I would expect from constructed data more than from an operations log. And 116 jobs sit exactly at 50000 MB, so I do not know what happens above the cap. I only know the guard will send those rows to review.

I also peeked, mildly. The flag cuts (1 GB, queue 100, concurrent 15, latency 500 ms, hours 02–04) came from looking at all six months. On the March–May dev folds the hand-picked flags have AUC 0.6283 and quantile bins fit inside each training fold have AUC 0.6158. I am reporting both. I did not pick the champion on June.

## Results table

June holdout, 6743 jobs. No calibrator was selected for any model. Cost is the mean per job at p* = 0.0909. "Cost minus alert-all" is model cost minus 1.6034. Positive means worse than alerting everyone.

| model | AUC | Brier | logloss | ECE | cost | alert share | cost minus alert-all |
|---|---:|---:|---:|---:|---:|---:|---:|
| prior | 0.5000 | 0.15902 | 0.49818 | 0.0075 | 1.6034 | 1.0000 | 0.0000 |
| logreg_raw | 0.6116 | 0.15485 | 0.48567 | 0.0171 | 1.6174 | 0.9939 | 0.0139 |
| logreg_eng (champion) | 0.6316 | 0.15342 | 0.48107 | 0.0140 | 1.6049 | 0.9991 | 0.0015 |
| lightgbm | 0.6225 | 0.15391 | 0.48273 | 0.0128 | 1.6034 | 1.0000 | 0.0000 |
| alert everything |  |  |  |  | 1.6034 | 1.0000 |  |
| alert nothing |  |  |  |  | 3.9656 | 0.0000 |  |

The champion's gap against alert-all is 0.0015, 95% interval -0.0024 to 0.0086.

Calibration on the champion, scored on June after the choice was locked on March–May:

| method | June Brier | June ECE |
|---|---:|---:|
| none (chosen) | 0.15342 | 0.0140 |
| Platt | 0.15374 | 0.0186 |
| isotonic | 0.15356 | 0.0173 |

Dev Brier was 0.15877 with no calibrator, 0.15917 with Platt, 0.15899 with isotonic. A calibrator is kept only if dev Brier improves by at least 0.0001. None did. The June ECE of 0.0140 sits between the noise-floor mean 0.0117 and its 95th percentile 0.0160, so I do not read it as miscalibration.

![June reliability](reports/reliability.png)

![June cost against the threshold](reports/cost_vs_threshold.png)

## What I left out and why

I did not refit the served model on June. The holdout would no longer match the model I can explain.

I did not add a "review if p is near the threshold" band. Under these costs that band is more expensive than alerting, and June already shows the guard's real cost.

I did not hunt for a model whose only job was to beat alert-all on June. That would be fitting the test.

LightGBM's reasons use the booster's `pred_contrib` (TreeSHAP). The champion does not. Its reasons are coefficient times (value minus training mean), summed back to the raw column. A unit test checks that those contributions plus the base equal the logit.

The first Docker run failed because the slim image has no `libgomp.so.1`, which LightGBM needs even to import. I installed `libgomp1` in the image and ran it again. The README has the timings from that run.

The API is deployed from the Docker image on Render's free plan: https://imdx-failure-early-warning-o4bd.onrender.com . Health, a normal predict, and a 422 for `size_mb` -1 all matched the local checks. A warm batch of 1000 rows took 3.2–4.1 seconds from here, which misses the 2 second target. Local Docker did the same batch in under 0.05 seconds, so I am not calling the model slow. The free host is.

The `future.csv` I use to check `make predict` is 300 training rows that I edited. It is not the grader's file.

## AI log

The coding assistant was used for the brief, the data audit, the pipeline, the API, the drift report, the tests, and these notes. I checked the figures against `reports/results.md`, `reports/eda.md` and `reports/drift_validation_weeks.md` after `python -m imdx.train`.

Three times the assistant was wrong or incomplete, and what I did:

1. Its first `ece()` returned 0 for a constant prediction, so the prior looked perfectly calibrated. A unit test (`test_ece_is_zero_for_perfect_and_positive_for_wrong`) catches that. `_edges()` now keeps a single bin, and ECE is the absolute gap between the constant and the observed rate. On June the prior's ECE is 0.0075, not 0.
2. The first leakage pass divided partial bytes by `size_mb * 1e6` and quoted raw AUCs of about 0.403 and 0.000. 0.000 is not a chance result; it is perfect separation pointed at success. The report now uses `2**20` and also quotes max(AUC, 1-AUC). Successes sit on 1 only with `2**20` (measured minimum 0.999994). A constant rescaling does not change AUC, which is why `1e6` looked separable and still had the wrong unit.
3. The first drift report treated a 3-day stub as a week and computed PSI with no smoothing, which blew up a 60-level tenant column. PSI now uses add-one smoothing, and the week report keeps only complete 7-day windows. The eight real weeks top out between PSI 0.0253 and 0.0492, with nothing flagged.

Incomplete, and disclosed rather than fixed away: the hand-picked cuts were chosen from EDA on all six months. I compared them with in-fold quantile bins (dev AUC 0.6283 vs 0.6158) instead of pretending the cuts were pre-registered.
