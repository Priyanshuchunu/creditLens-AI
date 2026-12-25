import importlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.evaluation import evaluate, psi
from src.features import BILLS, FIELDS, PAYMENTS, STATUS, FinancialFeatures, engineer

PROFILE = {"LIMIT_BAL":120000, **dict.fromkeys(STATUS,0), **dict.fromkeys(BILLS,42000),
           **dict.fromkeys(PAYMENTS,3200)}


def test_feature_contract():
    frame = pd.DataFrame([PROFILE, {**PROFILE, "PAY_0":2, "LIMIT_BAL":80000}])
    actual = engineer(frame)
    assert actual.latest_utilization.tolist() == [.35,.525]
    assert actual.months_behind.tolist() == [0,1]
    transform = FinancialFeatures().fit(frame)
    missing = pd.DataFrame([{**PROFILE,"BILL_AMT1":None}])
    assert transform.transform(missing).notna().all().all()


def test_calibration_metrics():
    metrics = evaluate([0,0,1,1], np.array([.1,.2,.8,.9]), .5)
    assert metrics["roc_auc"] == metrics["pr_auc"] == metrics["f1"] == 1
    assert metrics["confusion"] == [[2,0],[0,2]]
    assert psi([4,6],[4,6]) == 0
    assert psi([4,6],[0,10]) > 0


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db_path = (tmp_path_factory.mktemp("creditlens")/"test.db").as_posix()
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"
    module = importlib.import_module("backend.main")
    with TestClient(module.app) as client:
        yield client
    os.environ.pop("DATABASE_URL",None)


def test_health_openapi_and_validation(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert "/api/what-if" in client.get("/openapi.json").json()["paths"]
    response = client.post("/api/predict",json={**PROFILE,"LIMIT_BAL":-1,"identity":"private"})
    assert response.status_code == 422
    assert "private" not in response.text
    assert client.post("/api/batch",json=[]).status_code == 422


def test_policy(client):
    assert client.put("/api/policy",json={"moderate":.6,"high":.3}).status_code == 422
    assert client.put("/api/policy",json={"review":.45,"min_monitoring_count":10}).status_code == 200
    assert client.get("/api/policy").json()["review"] == .45


@pytest.mark.skipif(not Path("models/active.txt").exists(), reason="Train a model before running artifact integration tests")
def test_artifact_workflows(client):
    report = client.get("/api/metrics").json()
    assert len(report["models"]) == 4
    assert report["models"][report["champion"]]["n"] == 6000
    assert client.get("/api/explain").json()["features"]
    count = len(client.get("/api/history").json())
    predicted = client.post("/api/predict",json=PROFILE)
    assert predicted.status_code == 200
    row = predicted.json()
    assert 0 < row["probability"] < 1
    batch = client.post("/api/batch",json=[PROFILE]*10).json()
    assert len(batch) == 10
    explanation = client.post("/api/explain",json=PROFILE).json()
    assert explanation["output"] == pytest.approx(explanation["base"]+sum(x["value"] for x in explanation["contributors"]))
    assert explanation["prediction"]["probability"] == pytest.approx(row["probability"])
    response = client.post("/api/what-if",json={"baseline":PROFILE,"scenario":{**PROFILE,"PAY_AMT1":5000}})
    assert response.status_code == 200
    assert response.json()["baseline"]["probability"] == row["probability"]
    history = client.get("/api/history").json()
    assert len(history) == count+11
    assert "bins" not in history[0] and not set(FIELDS).intersection(history[0])
    assert client.get("/api/portfolio").json()["count"] == count+11
    assert client.put(f"/api/history/{row['id']}/label",json={"defaulted":1}).status_code == 200
    assert client.put(f"/api/history/{batch[0]['id']}/label",json={"defaulted":0}).status_code == 200
    monitor = client.get("/api/monitoring").json()
    assert monitor["label_count"] == 2
    assert monitor["observed_performance"]["roc_auc"] == .5
    assert len(monitor["drift"]) == len(FIELDS)
