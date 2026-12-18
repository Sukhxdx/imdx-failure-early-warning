"""Retrain from data/train.csv and write the model, plots, and reports.

`make run` calls this module. June is not used to pick the model, the
regularisation, the LightGBM settings, or the calibrator.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from imdx import calibration as calibration_mod
from imdx.config import (
    ARTIFACT_PATH,
    C_FN,
    C_FP,
    REPORT_DIR,
    SEED,
    THRESHOLD,
)
from imdx.data import load_jobs
from imdx.drift import shifted_batch_report, validation_week_report
from imdx.eda import run_eda
from imdx.features import TreeFrame
from imdx.metrics import (
    alert_share,
    auc,
    bootstrap_diff,
    brier,
    ece,
    expected_cost,
    logloss,
    reliability_table,
)
from imdx.models import LinearFailModel, PriorModel, TreeFailModel
from imdx.ood import OODGuard
from imdx.validation import (
    dev_time_folds,
    group_folds,
    june_split,
    random_folds,
    tenant_time_folds,
)

C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
DOUBLED_FP = 4.0
DOUBLED_THRESHOLD = DOUBLED_FP / (DOUBLED_FP + C_FN)


def _lgbm_params(overrides: dict | None = None) -> dict:
    params = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 8,
        "min_child_samples": 50,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
    }
    if overrides:
        params.update(overrides)
    return params


def _search_configs() -> list[dict]:
    # The first config is one I want in the search. The other 14 are a
    # fixed-seed sample, so the search is repeatable.
    named = {
        "n_estimators": 500,
        "learning_rate": 0.02,
        "num_leaves": 4,
        "min_child_samples": 400,
        "subsample": 0.7,
        "colsample_bytree": 0.5,
        "reg_lambda": 5.0,
    }
    rng = np.random.default_rng(SEED)
    configs = [named]
    for _ in range(14):
        configs.append(
            {
                "n_estimators": int(rng.choice([200, 500])),
                "learning_rate": float(rng.choice([0.02, 0.05, 0.1])),
                "num_leaves": int(rng.choice([4, 8, 16])),
                "min_child_samples": int(rng.choice([50, 200, 400])),
                "subsample": float(rng.choice([0.7, 0.9, 1.0])),
                "colsample_bytree": float(rng.choice([0.5, 0.8, 1.0])),
                "reg_lambda": float(rng.choice([0.0, 1.0, 5.0])),
            }
        )
    return configs


def _fit(kind: str, df: pd.DataFrame, settings: dict):
    y = df["failed"].to_numpy(dtype=int)
    if kind == "prior":
        return PriorModel().fit(df, y)
    if kind == "logreg_raw":
        return LinearFailModel(C=1.0, engineered=False, use_tenant=True, mode="none").fit(df, y)
    if kind == "logreg_eng":
        return LinearFailModel(
            C=settings["C"], engineered=True, use_tenant=True, mode="hand"
        ).fit(df, y)
    if kind == "logreg_quantile":
        return LinearFailModel(
            C=settings["C"], engineered=True, use_tenant=True, mode="quantile"
        ).fit(df, y)
    if kind == "lightgbm":
        return TreeFailModel(_lgbm_params(settings.get("lgbm"))).fit(df, y)
    raise ValueError(kind)


def _oof(df: pd.DataFrame, folds, kind: str, settings: dict) -> np.ndarray:
    scores = np.full(len(df), np.nan, dtype=float)
    for train_idx, test_idx in folds:
        model = _fit(kind, df.iloc[train_idx], settings)
        scores[test_idx] = model.predict_proba(df.iloc[test_idx])
    return scores


def _pooled(y, p) -> dict:
    mask = np.isfinite(p)
    return _pack(y[mask], p[mask])


def _pack(y, p, review=None) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    return {
        "n": int(len(y)),
        "failure_rate": float(y.mean()),
        "auc": auc(y, p),
        "brier": brier(y, p),
        "logloss": logloss(y, p),
        "ece": ece(y, p),
        "cost": expected_cost(y, p, review=review),
        "alert_share": alert_share(p, review=review),
        "cost_alert_all": expected_cost(y, np.ones(len(y))),
        "cost_alert_none": expected_cost(y, np.zeros(len(y))),
    }


def _subset_auc(y, p, mask) -> float:
    return auc(y[mask], p[mask])


def _leakage(df: pd.DataFrame) -> dict:
    y = df["failed"].to_numpy(dtype=int)
    frame = TreeFrame().fit(df)
    clean = frame.transform(df)
    leaky = np.column_stack(
        [
            clean,
            df["actual_duration_s"].to_numpy(dtype=float),
            df["retry_count"].to_numpy(dtype=float),
            df["partial_bytes_transferred"].to_numpy(dtype=float),
            df["error_code"].notna().to_numpy(dtype=float),
        ]
    )

    def cross_val(matrix: np.ndarray) -> np.ndarray:
        scores = np.zeros(len(df), dtype=float)
        for train_idx, test_idx in random_folds(df):
            model = LGBMClassifier(
                **_lgbm_params({"n_estimators": 120}),
                objective="binary",
                random_state=SEED,
                n_jobs=1,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
            model.fit(matrix[train_idx], y[train_idx])
            scores[test_idx] = model.predict_proba(matrix[test_idx])[:, 1]
        return scores

    print("leakage demo: clean features", flush=True)
    clean_p = cross_val(clean)
    print("leakage demo: leaky columns", flush=True)
    leaky_p = cross_val(leaky)
    train_idx, test_idx = june_split(df["job_start_ts"])
    print("leakage demo: leaky columns, June split", flush=True)
    model = LGBMClassifier(
        **_lgbm_params({"n_estimators": 120}),
        objective="binary",
        random_state=SEED,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    model.fit(leaky[train_idx], y[train_idx])
    june_p = model.predict_proba(leaky[test_idx])[:, 1]
    return {
        "random_5fold_clean": _pack(y, clean_p),
        "random_5fold_leaky": _pack(y, leaky_p),
        "june_leaky": _pack(y[test_idx], june_p),
    }


def _tune(df: pd.DataFrame, folds) -> dict:
    y = df["failed"].to_numpy(dtype=int)
    c_rows = []
    best_c = C_GRID[0]
    best_loss = None
    for C in C_GRID:
        print(f"tune logreg_eng C={C}", flush=True)
        scores = _oof(df, folds, "logreg_eng", {"C": C})
        loss = logloss(y[np.isfinite(scores)], scores[np.isfinite(scores)])
        c_rows.append({"C": C, "dev_logloss": loss})
        if best_loss is None or loss < best_loss:
            best_loss = loss
            best_c = C

    print("tune lightgbm default", flush=True)
    default_scores = _oof(df, folds, "lightgbm", {"lgbm": _lgbm_params()})
    default_loss = logloss(y[np.isfinite(default_scores)], default_scores[np.isfinite(default_scores)])
    search = []
    best_params = _lgbm_params()
    best_lgb = default_loss
    for i, config in enumerate(_search_configs(), start=1):
        print(f"tune lightgbm config {i}/15", flush=True)
        scores = _oof(df, folds, "lightgbm", {"lgbm": config})
        loss = logloss(y[np.isfinite(scores)], scores[np.isfinite(scores)])
        search.append({"params": config, "dev_logloss": loss})
        if loss < best_lgb:
            best_lgb = loss
            best_params = config
    return {
        "logreg_C": c_rows,
        "chosen_C": best_c,
        "lightgbm_default_logloss": default_loss,
        "lightgbm_search": search,
        "chosen_lightgbm": best_params,
        "chosen_lightgbm_logloss": best_lgb,
    }


def _scheme_scores(df: pd.DataFrame, kind: str, settings: dict) -> dict:
    y = df["failed"].to_numpy(dtype=int)
    ts = pd.to_datetime(df["job_start_ts"], utc=True)
    print(f"scheme {kind} random", flush=True)
    random_p = _oof(df, random_folds(df), kind, settings)
    print(f"scheme {kind} group", flush=True)
    group_p = _oof(df, group_folds(df), kind, settings)
    print(f"scheme {kind} time-dev", flush=True)
    time_p = _oof(df, dev_time_folds(ts), kind, settings)
    print(f"scheme {kind} tenant-time", flush=True)
    tenant_p = _oof(df, tenant_time_folds(df), kind, settings)
    mar_may = ((ts >= "2026-03-01") & (ts < "2026-06-01")).to_numpy()
    may_on = (ts >= "2026-05-01").to_numpy()
    return {
        "y": y,
        "random": random_p,
        "group": group_p,
        "time": time_p,
        "tenant_time": tenant_p,
        "mar_may": mar_may,
        "may_on": may_on,
    }


def _scheme_summary(block: dict) -> dict:
    y = block["y"]
    random_p = block["random"]
    group_p = block["group"]
    time_p = block["time"]
    tenant_p = block["tenant_time"]
    mar_may = block["mar_may"]
    may_on = block["may_on"]

    def gap(mask, other):
        return bootstrap_diff(y[mask], random_p[mask], other[mask], auc, n_boot=800)

    return {
        "random": _pooled(y, random_p),
        "random_may_jun": {"auc": _subset_auc(y, random_p, may_on), "n": int(may_on.sum())},
        "random_mar_may": {"auc": _subset_auc(y, random_p, mar_may), "n": int(mar_may.sum())},
        "time_dev": _pooled(y, time_p),
        "group": _pooled(y, group_p),
        "tenant_time": _pooled(y, tenant_p),
        "gap_random_minus_group": gap(np.ones(len(y), dtype=bool), group_p),
        "gap_random_minus_time": gap(mar_may, time_p),
        "gap_random_minus_tenant_time": gap(may_on, tenant_p),
    }


def _apply_saved_calibrator(method: str, fold_ps, fold_ys, june_p):
    if method == "none":
        return june_p, None
    p_train = np.concatenate(fold_ps)
    y_train = np.concatenate(fold_ys)
    if method == "platt":
        model = calibration_mod.PlattCalibrator().fit(p_train, y_train)
    else:
        model = calibration_mod.IsotonicCalibrator().fit(p_train, y_train)
    return model.transform(june_p), model


def _noise_floor(p, n_sims: int = 200) -> dict:
    rng = np.random.default_rng(SEED)
    p = np.asarray(p, dtype=float)
    values = []
    for _ in range(n_sims):
        drawn = rng.random(len(p)) < p
        values.append(ece(drawn, p))
    values = np.asarray(values)
    return {"mean": float(values.mean()), "p95": float(np.quantile(values, 0.95)), "n_sims": n_sims}


def _save_plots(y, p) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = reliability_table(y, p)
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([0, 0.4], [0, 0.4], color="0.55", linewidth=1, label="perfect")
    ax.scatter(
        [row["mean_p"] for row in table],
        [row["mean_y"] for row in table],
        s=[max(25, row["n"] / 25) for row in table],
        zorder=3,
    )
    ax.set_xlim(0, 0.4)
    ax.set_ylim(0, 0.4)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed failure rate")
    ax.set_title("June holdout, champion")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "reliability.png", dpi=120)
    plt.close(fig)

    thresholds = np.linspace(0.02, 0.50, 97)
    costs = [expected_cost(y, p, threshold=float(t)) for t in thresholds]
    doubled = [expected_cost(y, p, threshold=float(t), c_fp=DOUBLED_FP) for t in thresholds]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(thresholds, costs, label="false alarm costs 2")
    ax.plot(thresholds, doubled, label="false alarm costs 4")
    ax.axvline(THRESHOLD, color="C1", linestyle="--", label="threshold 2/22")
    ax.axvline(DOUBLED_THRESHOLD, color="C2", linestyle="--", label="threshold 4/24")
    ax.set_xlabel("Alert if P(fail) is above")
    ax.set_ylabel("Mean cost per June job")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "cost_vs_threshold.png", dpi=120)
    plt.close(fig)


def _version(model: LinearFailModel) -> str:
    payload = {
        "C": model.C,
        "mode": model.mode,
        "names": model.design_.feature_names_,
        "coef": np.round(model.coef_, 6).tolist(),
        "intercept": round(model.intercept_, 6),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:8]
    return f"imdx-failwarn-logreg_eng-{digest}"


def _write_reports(payload: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (REPORT_DIR / "results.md").write_text(_results_md(payload), encoding="utf-8")
    (REPORT_DIR / "eda.md").write_text(_eda_md(payload["eda"]), encoding="utf-8")
    (REPORT_DIR / "drift_validation_weeks.md").write_text(_drift_md(payload["drift"]), encoding="utf-8")


def _f(value, digits):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _results_md(payload: dict) -> str:
    lines = [
        "# Results",
        "",
        "Generated by `python -m imdx.train`. June was not used to choose the model.",
        "",
        f"Champion: `{payload['champion']}` with C={payload['tuning']['chosen_C']}, "
        f"calibrator `{payload['calibration']['chosen']}`.",
        f"Model version: `{payload['model_version']}`.",
        f"Served model is fit on rows before 1 June 2026 ({payload['train_rows']} rows). "
        f"June holdout: {payload['june_rows']} rows.",
        "",
        "## June holdout",
        "",
        "| model | AUC | Brier | logloss | ECE | cost | alert share | cost minus alert-all |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in payload["june"].items():
        gap = ""
        if "cost_gap_vs_alert_all" in row:
            gap = _f(row["cost_gap_vs_alert_all"]["point"], 4)
        lines.append(
            f"| {name} | {_f(row.get('auc'), 4)} | {_f(row.get('brier'), 5)} | {_f(row.get('logloss'), 5)} | "
            f"{_f(row.get('ece'), 4)} | {_f(row.get('cost'), 4)} | {_f(row.get('alert_share'), 4)} | {gap or 'n/a'} |"
        )
    lines += [
        "",
        f"Alert-all cost { _f(payload['june_reference']['alert_all'], 4) }, "
        f"alert-none cost { _f(payload['june_reference']['alert_none'], 4) }.",
        "",
        "## Champion cost gap vs alert-all (June, 95% bootstrap)",
        "",
        f"Point {_f(payload['june_champion_gap']['point'], 4)}, "
        f"interval {_f(payload['june_champion_gap']['lo'], 4)} to {_f(payload['june_champion_gap']['hi'], 4)}.",
        "",
        "## Doubled false-alarm cost (4 instead of 2), champion, June",
        "",
        f"Threshold { _f(DOUBLED_THRESHOLD, 4) }. "
        f"Alert share {_f(payload['doubled']['alert_share'], 4)}. "
        f"Cost {_f(payload['doubled']['cost'], 4)} vs alert-all {_f(payload['doubled']['alert_all'], 4)}. "
        f"Gap {_f(payload['doubled']['gap']['point'], 4)} "
        f"[{_f(payload['doubled']['gap']['lo'], 4)}, {_f(payload['doubled']['gap']['hi'], 4)}].",
        "",
        "## Validation schemes, champion and LightGBM",
        "",
    ]
    for model_name, block in payload["schemes"].items():
        lines.append(f"### {model_name}")
        lines.append("")
        lines.append("| scheme | n | AUC | cost | alert-all cost |")
        lines.append("|---|---:|---:|---:|---:|")
        for key in ("random", "time_dev", "group", "tenant_time"):
            row = block[key]
            lines.append(
                f"| {key} | {row['n']} | {_f(row['auc'], 4)} | {_f(row['cost'], 4)} | {_f(row['cost_alert_all'], 4)} |"
            )
        lines.append(
            f"| random on May-Jun rows | {block['random_may_jun']['n']} | {_f(block['random_may_jun']['auc'], 4)} |  |  |"
        )
        lines.append(
            f"| random on Mar-May rows | {block['random_mar_may']['n']} | {_f(block['random_mar_may']['auc'], 4)} |  |  |"
        )
        lines.append("")
        for label, gap_key in (
            ("random minus group", "gap_random_minus_group"),
            ("random minus time-dev", "gap_random_minus_time"),
            ("random minus tenant-time", "gap_random_minus_tenant_time"),
        ):
            gap = block[gap_key]
            lines.append(
                f"- {label}: {_f(gap['point'], 4)} [{_f(gap['lo'], 4)}, {_f(gap['hi'], 4)}]"
            )
        lines.append("")
    lines += [
        "## Calibration on dev months (champion probabilities)",
        "",
        f"Chosen: `{payload['calibration']['chosen']}`.",
        "",
    ]
    for method, score in payload["calibration"]["brier"].items():
        lines.append(f"- {method}: dev Brier {_f(score, 5)}")
    lines += [
        "",
        "June Brier and ECE under each method, applied after the choice was locked:",
        "",
    ]
    for method, row in payload["calibration_june"].items():
        lines.append(f"- {method}: Brier {_f(row['brier'], 5)}, ECE {_f(row['ece'], 4)}")
    lines += [
        "",
        f"ECE noise floor if the June probabilities were exactly right: "
        f"mean {_f(payload['ece_noise_floor']['mean'], 4)}, "
        f"95th percentile {_f(payload['ece_noise_floor']['p95'], 4)} "
        f"({payload['ece_noise_floor']['n_sims']} draws).",
        "",
        "## Tuning (dev logloss, March-May pooled)",
        "",
    ]
    for row in payload["tuning"]["logreg_C"]:
        lines.append(f"- logreg_eng C={row['C']}: {_f(row['dev_logloss'], 5)}")
    lines.append(f"- lightgbm default: {_f(payload['tuning']['lightgbm_default_logloss'], 5)}")
    lines.append(
        f"- lightgbm best of 15: {_f(payload['tuning']['chosen_lightgbm_logloss'], 5)} "
        f"params `{json.dumps(payload['tuning']['chosen_lightgbm'])}`"
    )
    lines += ["", "## Hand-picked flags vs in-fold quantile bins", ""]
    q = payload["quantile_comparison"]
    lines.append(f"Dev (Mar-May) AUC, hand-picked flags: {_f(q['hand_dev_auc'], 4)}")
    lines.append(f"Dev (Mar-May) AUC, quantile bins fit on each training fold: {_f(q['quantile_dev_auc'], 4)}")
    lines += ["", "## Leakage demo (LightGBM, not the champion)", ""]
    for name, row in payload["leakage"].items():
        lines.append(
            f"- {name}: AUC {_f(row['auc'], 4)}, Brier {_f(row['brier'], 4)}, cost {_f(row['cost'], 4)}"
        )
    lines += [
        "",
        "## Abstain on June (guard fit on January-May)",
        "",
        f"Rows flagged: {payload['abstain']['n_flagged']} of {payload['abstain']['n']} "
        f"({_f(100 * payload['abstain']['share'], 4)}%).",
        f"Trigger counts: `{json.dumps(payload['abstain']['trigger_counts'])}`.",
        f"Cost with abstain {_f(payload['abstain']['cost_with'], 4)} vs without {_f(payload['abstain']['cost_without'], 4)}.",
        f"Unseen-tenant rule switched off, cost {_f(payload['abstain']['cost_tenant_rule_off'], 4)} "
        f"(same rows, other triggers kept).",
        "",
        f"Operating threshold p* = {_f(THRESHOLD, 4)} = {C_FP:.0f}/{C_FP + C_FN:.0f}.",
        "",
    ]
    return "\n".join(lines)


def _eda_md(eda: dict) -> str:
    lines = [
        "# EDA",
        "",
        "Generated by `python -m imdx.train`.",
        "",
        f"- Rows: {eda['n_rows']}. Columns: {eda['n_columns']}.",
        f"- Failure rate: {_f(eda['failure_rate'], 5)} ({eda['n_failures']} failures).",
        f"- Tenants: {eda['n_tenants']}.",
        f"- Timestamps: {eda['min_ts']} to {eda['max_ts']}.",
        f"- Duplicate rows: {eda['duplicate_rows']}. Duplicate job_id: {eda['duplicate_job_id']}.",
        f"- Nulls: `{json.dumps(eda['null_counts'])}`.",
        f"- June rows: {eda['june_n']}. June failure rate: {_f(eda['june_failure_rate'], 5)}.",
        "",
        "## Are failures clustered in time?",
        "",
        f"- Day x failed chi-square {_f(eda['daily_chi2']['chi2'], 2)}, "
        f"df {eda['daily_chi2']['dof']}, p {_f(eda['daily_chi2']['p'], 4)}.",
        f"- Week x failed chi-square {_f(eda['weekly_chi2']['chi2'], 2)}, "
        f"df {eda['weekly_chi2']['dof']}, p {_f(eda['weekly_chi2']['p'], 4)}.",
        f"- Tenant x failed chi-square {_f(eda['tenant_chi2']['chi2'], 2)}, "
        f"df {eda['tenant_chi2']['dof']}, p {eda['tenant_chi2']['p']:.4e}.",
        f"- Tenant failure rates range {_f(eda['tenant_rate_min'], 4)} to {_f(eda['tenant_rate_max'], 4)}, "
        f"sd {_f(eda['tenant_rate_sd'], 4)}. Mean binomial noise sd {_f(eda['tenant_rate_noise_sd'], 4)}.",
        f"- Tenant-by-month interaction likelihood-ratio {_f(eda['tenant_month_interaction']['lr_stat'], 2)}, "
        f"df {eda['tenant_month_interaction']['dof']}, p {_f(eda['tenant_month_interaction']['p'], 4)}.",
        "",
        "## Slices",
        "",
    ]
    for name, row in eda["slices"].items():
        lines.append(f"- {name}: n={row['n']}, failure rate {_f(row['failure_rate'], 4)}")
    calm = eda["calm_segment"]
    lines += [
        "",
        "Calm segment (not sftp, no quota warning, size <= 1024 MB, latency < 500, "
        "queue <= 100, concurrent <= 15, hour not 02-04, file type not zip or tar.gz): "
        f"n={calm['n']}, failure rate {_f(calm['failure_rate'], 4)}.",
        "",
        f"Max absolute correlation among numeric columns: {_f(eda['max_abs_corr'], 4)} "
        f"({eda['max_abs_corr_pair'][0]} vs {eda['max_abs_corr_pair'][1]}).",
        f"Size maximum {eda['size_cap_mb']} MB, rows sitting on that maximum: {eda['n_at_size_cap']}.",
        "",
        "## Single-column separation",
        "",
        "separation = max(AUC, 1-AUC). The raw AUC is signed by the column's direction.",
        "",
    ]
    for name, row in eda["separation"].items():
        lines.append(
            f"- {name}: raw AUC {_f(row['auc'], 4)}, separation {_f(row['separation'], 4)}"
        )
    lines += [
        "",
        f"partial_bytes / (size_mb * 2**20): successes from {_f(eda['ratio_success_min'], 6)} "
        f"to {_f(eda['ratio_success_max'], 6)}; failure maximum {_f(eda['ratio_failure_max'], 6)}.",
        "A raw AUC of 0.0000 on that ratio is perfect separation in the success direction, not a null result. "
        "Dividing by 1e6 instead of 2**20 scales the ratio by a constant, so the AUC does not change, "
        "but successes no longer sit on 1. 2**20 is the byte size of one megabyte.",
        "",
    ]
    return "\n".join(lines)


def _drift_md(drift: dict) -> str:
    report = drift["weeks"]
    lines = [
        "# Drift on validation weeks",
        "",
        "Generated by `python -m imdx.train` and by `drift_report.py --weeks`.",
        "",
        f"Reference: {report['reference']} (n={report['reference_n']}).",
        f"PSI moderate >= {report['psi_moderate']}, major >= {report['psi_major']}. {report['smoothing']}.",
        "Only complete Monday-Sunday weeks are scored. 29-30 June is left out.",
        "",
        "| week start | rows | max PSI | features flagged |",
        "|---|---:|---:|---:|",
    ]
    for week in report["weeks"]:
        lines.append(
            f"| {week['week_start']} | {week['n']} | {_f(week['max_psi'], 4)} | {week['n_flagged']} |"
        )
    lines += ["", "## Shifted batch (constructed, not real)", ""]
    shifted = drift["shifted"]
    lines.append(f"Rows: {shifted['n']}. Flagged features: {len(shifted['flagged'])}.")
    for row in shifted["flagged"]:
        unseen = ", ".join(row["unseen"][:8]) if row["unseen"] else "none"
        lines.append(
            f"- {row['feature']}: PSI {_f(row['psi'], 4)} ({row['band']}), unseen: {unseen}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    np.random.seed(SEED)
    df = load_jobs()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"loaded {len(df)} rows", flush=True)

    eda = run_eda(df)
    dev_folds = dev_time_folds(df["job_start_ts"])
    tuning = _tune(df, dev_folds)
    settings = {"C": tuning["chosen_C"], "lgbm": tuning["chosen_lightgbm"]}
    print(f"chosen C={settings['C']}", flush=True)

    print("quantile-bin comparison", flush=True)
    y = df["failed"].to_numpy(dtype=int)
    hand_dev = _oof(df, dev_folds, "logreg_eng", settings)
    quantile_dev = _oof(df, dev_folds, "logreg_quantile", settings)
    dev_mask = np.isfinite(hand_dev)

    eng_block = _scheme_scores(df, "logreg_eng", settings)
    lgb_block = _scheme_scores(df, "lightgbm", settings)

    # Dev-fold probabilities for calibration, from the champion's time folds.
    fold_ps = []
    fold_ys = []
    for _train_idx, test_idx in dev_folds:
        fold_ps.append(eng_block["time"][test_idx])
        fold_ys.append(y[test_idx])
    calib = calibration_mod.choose_calibrator(fold_ps, fold_ys)

    train_idx, test_idx = june_split(df["job_start_ts"])
    print("fit June models", flush=True)
    june_models = {}
    june_scores = {}
    for kind in ("prior", "logreg_raw", "logreg_eng", "lightgbm"):
        model = _fit(kind, df.iloc[train_idx], settings)
        june_models[kind] = model
        june_scores[kind] = model.predict_proba(df.iloc[test_idx])

    champion = june_models["logreg_eng"]
    raw_june = june_scores["logreg_eng"]
    calibrated_june, calibrator = _apply_saved_calibrator(calib["chosen"], fold_ps, fold_ys, raw_june)
    y_june = y[test_idx]

    calib_june = {}
    for method in ("none", "platt", "isotonic"):
        scored, _model = _apply_saved_calibrator(method, fold_ps, fold_ys, raw_june)
        calib_june[method] = {"brier": brier(y_june, scored), "ece": ece(y_june, scored)}

    guard = OODGuard().fit(df.iloc[train_idx])
    review = guard.review_mask(df.iloc[test_idx])
    # Tenant rule off: refit is unnecessary; score triggers and drop that one.
    triggers = guard.triggers(df.iloc[test_idx])
    review_no_tenant = np.array(
        [any(name != "unseen_tenant" for name in row) for row in triggers], dtype=bool
    )
    trigger_counts: dict[str, int] = {}
    for row in triggers:
        for name in row:
            trigger_counts[name] = trigger_counts.get(name, 0) + 1

    def cost_gap(scores, c_fp=C_FP, threshold=THRESHOLD):
        def fn(yy, pp):
            return expected_cost(yy, pp, threshold=threshold, c_fp=c_fp)

        alert = np.ones(len(scores))
        return bootstrap_diff(y_june, scores, alert, fn, n_boot=800)

    june_table = {}
    for kind, scores in june_scores.items():
        used = calibrated_june if kind == "logreg_eng" else scores
        packed = _pack(y_june, used)
        packed["cost_gap_vs_alert_all"] = cost_gap(used)
        june_table[kind] = packed
    june_table["alert_all"] = {
        "n": int(len(y_june)),
        "auc": None,
        "brier": None,
        "logloss": None,
        "ece": None,
        "cost": expected_cost(y_june, np.ones(len(y_june))),
        "alert_share": 1.0,
    }
    june_table["alert_none"] = {
        "n": int(len(y_june)),
        "auc": None,
        "brier": None,
        "logloss": None,
        "ece": None,
        "cost": expected_cost(y_june, np.zeros(len(y_june))),
        "alert_share": 0.0,
    }

    doubled_cost = expected_cost(y_june, calibrated_june, threshold=DOUBLED_THRESHOLD, c_fp=DOUBLED_FP)
    doubled_all = expected_cost(y_june, np.ones(len(y_june)), threshold=DOUBLED_THRESHOLD, c_fp=DOUBLED_FP)

    version = _version(champion)
    artifact = {
        "model": champion,
        "guard": guard,
        "calibrator": calibrator,
        "threshold": THRESHOLD,
        "model_version": version,
        "trained_on": "job_start_ts < 2026-06-01",
        "feature_set": "logreg_eng",
        "C": settings["C"],
    }
    import joblib

    joblib.dump(artifact, ARTIFACT_PATH)
    _save_plots(y_june, calibrated_june)

    # Drop the large score vectors before writing JSON.
    schemes = {
        "logreg_eng": _scheme_summary(eng_block),
        "lightgbm": _scheme_summary(lgb_block),
    }
    drift = {
        "weeks": validation_week_report(df),
        "shifted": shifted_batch_report(df),
    }
    # validation_week_report returns the weeks dict; _drift_md expects drift["weeks"]["weeks"].
    # Keep the structure consistent: drift["weeks"] is the report dict.
    payload = {
        "champion": "logreg_eng",
        "model_version": version,
        "train_rows": int(len(train_idx)),
        "june_rows": int(len(test_idx)),
        "threshold": THRESHOLD,
        "tuning": tuning,
        "june": june_table,
        "june_reference": {
            "alert_all": june_table["alert_all"]["cost"],
            "alert_none": june_table["alert_none"]["cost"],
        },
        "june_champion_gap": june_table["logreg_eng"]["cost_gap_vs_alert_all"],
        "doubled": {
            "threshold": DOUBLED_THRESHOLD,
            "alert_share": alert_share(calibrated_june, threshold=DOUBLED_THRESHOLD),
            "cost": doubled_cost,
            "alert_all": doubled_all,
            "gap": cost_gap(calibrated_june, c_fp=DOUBLED_FP, threshold=DOUBLED_THRESHOLD),
        },
        "schemes": schemes,
        "calibration": calib,
        "calibration_june": calib_june,
        "ece_noise_floor": _noise_floor(calibrated_june),
        "quantile_comparison": {
            "hand_dev_auc": auc(y[dev_mask], hand_dev[dev_mask]),
            "quantile_dev_auc": auc(y[dev_mask], quantile_dev[dev_mask]),
        },
        "leakage": _leakage(df),
        "abstain": {
            "n": int(len(test_idx)),
            "n_flagged": int(review.sum()),
            "share": float(review.mean()),
            "trigger_counts": trigger_counts,
            "cost_with": expected_cost(y_june, calibrated_june, review=review),
            "cost_without": expected_cost(y_june, calibrated_june),
            "cost_tenant_rule_off": expected_cost(y_june, calibrated_june, review=review_no_tenant),
        },
        "eda": eda,
        "drift": {
            "weeks": drift["weeks"],
            "shifted": {
                "n": drift["shifted"]["n"],
                "flagged": drift["shifted"]["flagged"],
            },
        },
        "reliability_bins": reliability_table(y_june, calibrated_june),
    }
    # The week report embeds every feature PSI. That is fine for JSON, but trim
    # per-feature rows out of the markdown path by keeping them in JSON only.
    _write_reports(payload)
    print(f"wrote {ARTIFACT_PATH}", flush=True)
    print(f"champion June AUC {june_table['logreg_eng']['auc']:.4f} cost {june_table['logreg_eng']['cost']:.4f}", flush=True)


if __name__ == "__main__":
    main()
