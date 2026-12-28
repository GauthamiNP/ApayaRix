import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from apayarix.api import ROOT, app
from apayarix.data import RAW_COLUMNS

client = TestClient(app)


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(ROOT / "results" / "sample_transactions.csv")


def test_health_and_model():
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model").json()["detector"]


def test_score_keeps_order_and_finds_fraud(sample):
    picked = pd.concat([sample[sample["Class"] == 0].head(20), sample[sample["Class"] == 1]])
    body = {"transactions": picked[RAW_COLUMNS].to_dict("records")}
    results = client.post("/score", json=body).json()["results"]
    assert len(results) == len(picked)
    alerts = [r["alert"] for r in results]
    assert sum(alerts[:20]) <= 1 and sum(alerts[20:]) >= 10
    assert all((r["level"] == "High") == r["alert"] for r in results)


def test_bad_scoring_requests_are_rejected(sample):
    row = sample[RAW_COLUMNS].iloc[0].to_dict()
    assert client.post("/score", json={"transactions": []}).status_code == 422
    assert client.post("/score", json={"transactions": [{**row, "Amount": -1}]}).status_code == 422
    assert client.post("/score", json={"transactions": [{k: v for k, v in row.items() if k != "V3"}]}).status_code == 422
    assert client.post("/score", json={"transactions": [row], "alert_rate": 2}).status_code == 422


def test_transactions_can_be_listed_and_decided():
    listed = client.get("/transactions", params={"level": "High", "limit": 3}).json()
    assert listed["total"] >= len(listed["transactions"]) == 3
    first = listed["transactions"][0]
    assert first["decision"] is None
    url = f"/transactions/{first['id']}"
    assert client.put(f"{url}/decision", json={"status": "Cleared", "note": "Known customer"}).status_code == 200
    assert client.get(url).json()["decision"]["note"] == "Known customer"
    assert client.put(f"{url}/decision", json={"status": "Maybe"}).status_code == 422
    assert client.get("/transactions/TXN-nope").status_code == 404


def test_api_does_not_load_torch():
    code = "import sys, apayarix.api as a; a.model(); assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
