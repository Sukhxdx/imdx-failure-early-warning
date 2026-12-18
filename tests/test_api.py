"""API schema and decision codes, using a tiny fitted model."""

from __future__ import annotations

import os

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from imdx.models import LinearFailModel
from imdx.ood import OODGuard
from tests.test_rules import _jobs


@pytest.fixture()
def client(tmp_path, monkeypatch):
    df = _jobs()
    model = LinearFailModel(C=0.03, engineered=True, use_tenant=True).fit(df, df["failed"].to_numpy())
    guard = OODGuard().fit(df)
    path = tmp_path / "model.joblib"
    joblib.dump(
        {
            "model": model,
            "guard": guard,
            "calibrator": None,
            "threshold": 2 / 22,
            "model_version": "test-model",
        },
        path,
    )
    monkeypatch.setenv("MODEL_PATH", str(path))
    from api.main import app, clear_predictor_cache

    clear_predictor_cache()
    return TestClient(app)


def _payload(**overrides):
    row = {
        "job_id": "job_1",
        "tenant_id": "tenant_a",
        "file_type": "csv",
        "size_mb": 10.0,
        "protocol": "https",
        "source": "api",
        "region": "eu-west-1",
        "job_start_ts": "2026-03-02 10:00:00",
        "hour_of_day": 10,
        "day_of_week": 0,
        "concurrent_jobs": 1,
        "queue_depth": 2,
        "dest_latency_ms": 20,
        "chunk_size_mb": 8,
        "quota_warning": 0,
    }
    row.update(overrides)
    return row


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_version"] == "test-model"


def test_root_is_a_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "IMDX failure early warning" in response.text
    assert "test-model" in response.text


def test_predict_shape_and_codes(client):
    response = client.post("/predict", json=_payload())
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"p_fail", "decision", "reasons", "model_version"}
    assert body["decision"] in (0, 1, -1)
    assert len(body["reasons"]) == 3


def test_negative_size_is_422(client):
    response = client.post("/predict", json=_payload(size_mb=-1))
    assert response.status_code == 422


def test_unseen_tenant_is_review_not_422(client):
    response = client.post("/predict", json=_payload(tenant_id="tenant_999"))
    assert response.status_code == 200
    assert response.json()["decision"] == -1


def test_batch_preserves_order(client):
    rows = [
        _payload(job_id="a", tenant_id="tenant_999"),
        _payload(job_id="b", file_type="avro"),
        _payload(job_id="c"),
    ]
    response = client.post("/predict/batch", json={"rows": rows})
    assert response.status_code == 200
    decisions = [row["decision"] for row in response.json()["predictions"]]
    assert decisions[0] == -1
    assert decisions[1] == -1
    assert len(decisions) == 3


def test_cli_columns_and_odd_rows(tmp_path, monkeypatch):
    df = _jobs(80)
    model = LinearFailModel(C=1.0, engineered=False, use_tenant=True, mode="none").fit(
        df, df["failed"].to_numpy()
    )
    guard = OODGuard().fit(df)
    artifact = tmp_path / "model.joblib"
    joblib.dump(
        {
            "model": model,
            "guard": guard,
            "calibrator": None,
            "threshold": 2 / 22,
            "model_version": "cli-test",
        },
        artifact,
    )
    future = df.head(6).drop(columns=["failed"]).copy()
    future.loc[future.index[0], "tenant_id"] = "tenant_999"
    future.loc[future.index[1], "file_type"] = "avro"
    future.loc[future.index[2], "size_mb"] = 9_000_000
    later_ts = pd.Timestamp("2026-08-10 10:00:00", tz="UTC")
    future.loc[future.index[3], "job_start_ts"] = later_ts.strftime("%Y-%m-%d %H:%M:%S")
    future.loc[future.index[3], "hour_of_day"] = int(later_ts.hour)
    future.loc[future.index[3], "day_of_week"] = int(later_ts.day_of_week)
    src = tmp_path / "future.csv"
    dst = tmp_path / "pred.csv"
    future.to_csv(src, index=False)
    from imdx.predict_cli import main

    monkeypatch.delenv("ABSTAIN_ON_UNSEEN_TENANT", raising=False)
    os.environ["ABSTAIN_ON_UNSEEN_TENANT"] = "1"
    main(["--input", str(src), "--output", str(dst), "--model", str(artifact)])
    pred = pd.read_csv(dst)
    assert list(pred.columns) == ["job_id", "p_fail", "decision"]
    assert len(pred) == len(future)
    assert list(pred["job_id"]) == list(future["job_id"])
    assert set(pred["decision"]).issubset({-1, 0, 1})
    assert pred.loc[0, "decision"] == -1
    assert pred.loc[1, "decision"] == -1
    assert pred.loc[2, "decision"] == -1
    assert pred.loc[3, "decision"] != -1
