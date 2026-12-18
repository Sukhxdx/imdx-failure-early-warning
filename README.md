# IMDX failure early warning

A warning, at job start, that a transfer is likely to fail. The champion is logistic regression (`logreg_eng`, C=0.03, no calibrator). On the June holdout its AUC is 0.6316 and its mean cost is 1.6049 per job, against 1.6034 for alerting every job. It does not beat "alert everyone" at the brief's costs. Details and the plots are in `decisions.md`.

The served model is fit on jobs before 1 June 2026 and saved at `artifacts/model.joblib`. Version: `imdx-failwarn-logreg_eng-7832ebc4`.

Live API (Render, Docker, free instance, Singapore): https://imdx-failure-early-warning-o4bd.onrender.com

`GET /health` returned 200 with that model version. A valid `POST /predict` returned 200. `size_mb: -1` returned 422. A warm batch of 1000 rows returned 200 but took 4.090 s, 3.246 s, and 3.506 s from this machine. That is over the 2 second target. The same batch was about 0.03–0.05 s in local Docker, so the gap is the free host and the network, not the model. The free instance also sleeps when idle; the first request after sleep is slower than these warm numbers. I did not measure that cold start.

## Quickstart

Python 3.11. On macOS, LightGBM needs OpenMP once per machine:

```bash
brew install libomp
```

The Docker image installs `libgomp1` itself. A Linux server does not need the brew step.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make run
make predict INPUT=future.csv OUTPUT=pred.csv
make serve
make test
make drift-weeks
make docker-build
make docker-run
```

`make run` retrains from `data/train.csv`, overwrites `artifacts/model.joblib`, and rewrites `reports/`. It took about 72 seconds on one CPU here. `make predict` reads only the 15 columns known at job start and writes `job_id,p_fail,decision`. Decision is 1 (alert), 0 (ok) or -1 (review).

## Layout

```
data/train.csv                 assignment jobs
data_dictionary.md             column definitions
imdx/                          training, scoring, drift, metrics
api/main.py                    HTTP API
drift_report.py                PSI / KS CLI
artifacts/model.joblib         served model (also rebuilt by make run)
reports/                       results, plots, EDA, drift
tests/                         unit tests
Dockerfile                     API image
Makefile                       run, predict, test, drift-weeks, serve, docker
.env.example                   PORT, model path, abstain switch
decisions.md                   the write-up
```

## API

`GET /health` returns the model version.

`POST /predict` with one job, using only fields known at start:

```bash
curl -s http://127.0.0.1:8000/predict \
  -H 'content-type: application/json' \
  -d '{"job_id":"job_1","tenant_id":"tenant_041","file_type":"csv","size_mb":10,"protocol":"https","source":"api","region":"eu-west-1","job_start_ts":"2026-03-02 10:00:00","hour_of_day":10,"day_of_week":0,"concurrent_jobs":1,"queue_depth":2,"dest_latency_ms":20,"chunk_size_mb":8,"quota_warning":0}'
```

Response:

```json
{"p_fail": 0.21, "decision": 1, "reasons": [{"feature": "protocol", "contribution": 0.12}], "model_version": "imdx-failwarn-logreg_eng-7832ebc4"}
```

`reasons` is the top 3 raw columns by absolute contribution. For this model, contribution is coefficient times (value minus the training mean), summed across the one-hot and flag pieces of that column. Positive pushes toward failure.

`POST /predict/batch` takes `{"rows": [ ...same object... ]}`. The response is `{"predictions": [ ... ]}` in the same order.

A broken payload returns 422. `size_mb: -1` is a 422. An unknown file type or tenant is not a 422: the body is valid and `decision` is -1.

Timings I measured, warm, on this machine:

| where | single POST /predict (5 calls after one warmup) | POST /predict/batch, 1000 rows (3 calls after one warmup) |
|---|---|---|
| local uvicorn, 127.0.0.1:8000 | median 0.004 s | 0.042 s, 0.023 s, 0.053 s |
| Docker image, 127.0.0.1:8001 | 0.0071, 0.0063, 0.0059, 0.0052, 0.0053 s | 0.046 s, 0.026 s, 0.046 s |

Both are under 2 seconds. I did not run a larger load test. The first request after process start is slower; I did not count it.

Docker also returned 200 on `GET /health` and 422 on `size_mb: -1`. The first image failed at import (`libgomp.so.1` missing). The image in this repo installs `libgomp1`, and the timings above are from that image. I stopped the container after the check.

## Validation

| scheme | what it holds out | used to choose the model? |
|---|---|---|
| T | expanding window. Dev months are March, April, May. June is the test. | dev only |
| G | 5-fold GroupKFold on `tenant_id` | no, comparison |
| TG | train on 4/5 of tenants before 1 May, test the other 1/5 from 1 May | no, comparison |
| R | shuffled stratified 5-fold | no, the flattering comparison |

## Requirements

| id | requirement | status | evidence |
|---|---|---|---|
| R1 | leakage audit and a leaky-model demo | Done | `imdx/config.py` `LEAKY`; `reports/eda.md`; `reports/results.md` leakage section |
| R2 | time and tenant validation, plus a random split | Done | `imdx/validation.py`; `reports/results.md` schemes |
| R3 | at least 3 models, cost and AUC | Done | prior, `logreg_raw`, `logreg_eng`, LightGBM; June table in `reports/results.md` |
| R4 | Brier, reliability plot, ECE, calibration tried | Done | `reports/reliability.png`; calibration did not help (`reports/results.md`) |
| R5 | cost threshold and abstain | Done | `imdx/config.py` `THRESHOLD`; `imdx/ood.py`; `tests/test_rules.py` |
| R6 | `drift_report.py` on our own validation weeks | Done | `reports/drift_validation_weeks.md` |
| R7 | top 3 faithful reasons | Done | `imdx/models.py`; `test_linear_contributions_add_up_to_the_logit`; tree path `test_tree_pred_contrib_matches_raw_score` |
| R8 | API, batch under 2 s, 422, public URL | Partial | https://imdx-failure-early-warning-o4bd.onrender.com — health 200, predict 200, `size_mb` -1 is 422. Warm 1000-row batch on the free host was 3.2–4.1 s, over 2 s. Local Docker was under 2 s |
| R9 | `make predict` writes `job_id,p_fail,decision` | Done | `imdx/predict_cli.py`; `test_cli_columns_and_odd_rows`. Clean clone check below |

## Stand-ins and assumptions

| assumption | what I did |
|---|---|
| Timestamps are UTC | `job_start_ts` is parsed with UTC. Hour and weekday are checked against that. |
| 1 MB = 2**20 bytes | Used for the partial-bytes ratio. `1e6` is the wrong unit. |
| Costs are per job and then averaged | Miss 20, false alarm 2, review 4. |
| The threshold uses probabilities | p* = 2/22. A calibrator is kept only if dev Brier improves by at least 1e-4. None did. |
| Unseen tenant goes to review | The brief's rule. `ABSTAIN_ON_UNSEEN_TENANT=0` turns it off. Default is on. |
| Flag cuts came from EDA | 1 GB, queue 100, concurrent 15, latency 500 ms, hours 02–04, on all six months. Dev AUC 0.6283 vs 0.6158 for in-fold quantile bins. |
| `future.csv` in my own check is not the grader's file | I edit training rows. Dates after 30 June 2026 are allowed and are not themselves a review. |
| Free host | Deployed on Render's free Docker plan in Singapore. It sleeps when idle. Warm 1000-row batch from this network was 3.2–4.1 s. Cold start after sleep was not timed. The image loads `artifacts/model.joblib` and does not train on boot. |
| Reasons | Champion uses coefficient x (value - training mean). TreeSHAP via LightGBM `pred_contrib` is tested and is not what `/predict` returns. |
| Artifact is committed | Serving and `make predict` work without training. `make run` still rebuilds it from `data/train.csv`. |
| Pins | `requirements.txt` is pinned, including pandas 3.1.2. `httpx` is there because the API tests use it. |

## Not run

- A load test larger than 1000 rows.
- The cold start after the free instance has gone to sleep.
- The grader's hidden `future.csv`.

## Deploy this image

The service is already live at https://imdx-failure-early-warning-o4bd.onrender.com (`render.yaml`, free Docker web service). If it has to be created again:

1. Push `main` to GitHub.
2. Open https://dashboard.render.com and sign in.
3. New → Blueprint or Web Service → connect the GitHub repo.
4. Runtime: Docker. Dockerfile path: `Dockerfile`. Instance type: Free.
5. Environment: `PORT` is set by Render. The image already listens on `${PORT}`. Set `ABSTAIN_ON_UNSEEN_TENANT=1` and `MODEL_PATH=artifacts/model.joblib` if they are not picked up from `.env.example`.
6. Deploy. The free instance sleeps. Open `https://<service>.onrender.com/health` once, wait for the cold start, then retry.
7. Check `POST /predict`, `POST /predict` with `size_mb` -1 (expect 422), and a batch of 1000. Record the warm batch time. If it is over 2 seconds, write that down; do not claim the free tier met the limit unless the clock says so.

Hugging Face Spaces is the other option: Docker SDK, and set the Space port to 7860. The process listens on `PORT`, so set `PORT=7860` in the Space variables.

## Clean clone

I cloned this repo into a new directory, created a new virtualenv, installed `requirements.txt`, deleted `artifacts/model.joblib`, and ran `make run`. That retrained the artifact. June AUC was 0.6316 and cost was 1.6049, the same headline as `reports/results.md`.

I then built a 300-row `future.csv` with only the 15 known-at-start columns. Twenty rows had July or August 2026 timestamps with hour and weekday set from the new timestamp. One row had `tenant_999`, one had file type `avro`, one had `size_mb` 9000000. `make predict` wrote `job_id,p_fail,decision` in the same order. The three odd rows were decision -1. The later-date rows were not. `make test` passed 15 tests. `make drift-weeks` exited 0.

Repeat of that check, on macOS after `brew install libomp`:

```bash
git clone <repo-url> imdx-check
cd imdx-check
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
rm -f artifacts/model.joblib
make run
make test
make drift-weeks
```
