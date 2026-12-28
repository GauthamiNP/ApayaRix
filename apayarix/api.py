"""HTTP API. Run with: python -m uvicorn apayarix.api:app"""

import os

# See app.py: this avoids crashes on Macs and has to run before scikit-learn is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, create_model

from . import store
from .data import RAW_COLUMNS
from .evaluate import alert_threshold
from .pipeline import load_model, risk_levels, score, suspicion

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

app = FastAPI(
    title="ApayaRix",
    description="Scores card transactions and records analyst decisions. "
    "There is no sign-in, so keep it on your own computer.",
)

Number = Annotated[float, Field(allow_inf_nan=False)]
Amount = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Transaction = create_model(
    "Transaction", **{c: (Amount if c == "Amount" else Number, ...) for c in RAW_COLUMNS}
)
Status = Literal[tuple(store.STATUSES)]
Level = Literal["High", "Medium", "Low"]


class ScoreRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=5000)
    alert_rate: float | None = Field(None, gt=0, lt=1, description="Share of everyday traffic to flag")


class Decision(BaseModel):
    status: Status
    note: str = Field("", max_length=5000)


@lru_cache
def model():
    return load_model(ROOT / "models" / "apayarix.joblib", RESULTS / "quickstart.npz")


@lru_cache
def test_period():
    """The recorded transactions the dashboard opens with, scored and indexed by ID."""
    df = pd.read_parquet(RESULTS / "transactions.parquet")
    reference = model()["reference_scores"]
    df["suspicion"] = suspicion(reference, df["raw_score"].to_numpy())
    df["alert"] = df["raw_score"] > alert_threshold(reference, model()["alert_rate"])
    df["level"] = risk_levels(df["suspicion"], df["alert"])
    df = df.sort_values("raw_score", ascending=False)
    return df.set_index("id", drop=False), store.fingerprint(df.sort_values("id"))


def describe(row, decision):
    return {
        "id": row["id"], "time": float(row["Time"]), "amount": float(row["Amount"]),
        "suspicion": round(float(row["suspicion"]), 4), "level": row["level"], "alert": bool(row["alert"]),
        "decision": decision,
    }


def find(transaction_id):
    df, dataset = test_period()
    if transaction_id not in df.index:
        raise HTTPException(404, f"No transaction {transaction_id}")
    return df.loc[transaction_id], dataset


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model")
def model_details():
    """The detector in use and how it did on the test period."""
    results = json.loads((RESULTS / "metrics.json").read_text())
    name = model()["name"]
    test = results["models"].get(name, {}).get("test")
    return {"detector": name, "alert_rate": model()["alert_rate"], "test_results": test}


@app.post("/score")
def score_transactions(request: ScoreRequest):
    """Score transactions. Results come back in the order you sent them."""
    df = pd.DataFrame([t.model_dump() for t in request.transactions])
    scored = score(model(), df, request.alert_rate).sort_index()
    levels = risk_levels(scored["suspicion"], scored["alert"])
    return {"results": [
        {"suspicion": round(float(s), 4), "level": level, "alert": bool(a), "oddest_features": odd}
        for s, level, a, odd in zip(scored["suspicion"], levels, scored["alert"], scored["oddest_features"])
    ]}


@app.get("/transactions")
def list_transactions(
    level: Level | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Transactions from the test period, most suspicious first."""
    df, dataset = test_period()
    if level:
        df = df[df["level"] == level]
    decisions = store.load_decisions(dataset)
    page = df.iloc[offset : offset + limit]
    return {"total": len(df), "transactions": [describe(r, decisions.get(r["id"])) for _, r in page.iterrows()]}


@app.get("/transactions/{transaction_id}")
def get_transaction(transaction_id: str):
    row, dataset = find(transaction_id)
    return describe(row, store.load_decisions(dataset).get(transaction_id))


@app.put("/transactions/{transaction_id}/decision")
def put_decision(transaction_id: str, decision: Decision):
    """Record a decision. The dashboard shows it too, because both use the same database."""
    _, dataset = find(transaction_id)
    return store.save_decision(dataset, transaction_id, decision.status, decision.note)
