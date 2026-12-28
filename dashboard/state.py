"""The transactions on screen, their risk levels and the decisions made about them."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from apayarix.evaluate import alert_threshold
from apayarix.pipeline import MEDIUM, deviations, load_model, load_quickstart, make_features, risk_levels, suspicion
from apayarix.store import STATUSES, fingerprint, load_decisions, save_decision

ROOT = Path(__file__).parent.parent
MODEL = ROOT / "models" / "apayarix.joblib"
RESULTS = ROOT / "results"
QUICKSTART = RESULTS / "quickstart.npz"
BUDGETS = [0.1, 0.2, 0.5, 1.0]


def _stamp(path):
    return path.stat().st_mtime if path.exists() else 0


@st.cache_data(show_spinner=False)
def _metrics(stamp):
    return json.loads((RESULTS / "metrics.json").read_text())


def metrics():
    return _metrics(_stamp(RESULTS / "metrics.json"))


@st.cache_data(show_spinner=False)
def _test_period(stamp):
    df = pd.read_parquet(RESULTS / "transactions.parquet")
    return df, fingerprint(df)


@st.cache_resource(show_spinner=False)
def _summary(stamp):
    return load_quickstart(QUICKSTART, with_model=False)


@st.cache_resource(show_spinner="Getting the detector ready")
def _model(model_stamp, quickstart_stamp):
    return load_model(MODEL, QUICKSTART)


@st.cache_data(show_spinner="Scoring your transactions", max_entries=3)
def _score_upload(file, stamps):
    # Exact parsing, so the same file always gets the same fingerprint.
    df = pd.read_csv(file, float_precision="round_trip")
    if df.empty:
        raise ValueError("The file has no transactions.")
    if "Class" in df and not df["Class"].isin([0, 1]).all():
        raise ValueError("Class must be 0 or 1.")
    df["raw_score"] = _model(*stamps)["model"].score(make_features(df))
    df["id"] = [f"TXN-{i:06d}" for i in range(len(df))]
    return df, fingerprint(df)


def use_upload(file):
    """Score an uploaded CSV and show it on every page. Raises ValueError if it can't be used."""
    if file is None:
        st.session_state.pop("upload", None)
        return
    stamps = (_stamp(MODEL), _stamp(QUICKSTART))
    try:
        scored, dataset = _score_upload(file, stamps)
    except ValueError:
        st.session_state.pop("upload", None)
        raise
    st.session_state["upload"] = {
        "df": scored, "name": file.name, "dataset": dataset, "bundle": _model(*stamps),
    }


def budget():
    """Share of everyday transactions to flag, in percent."""
    return st.session_state.get("budget") or 0.2


def open_case(dataset, transaction_id):
    """Remember which transaction is open. Kept per dataset, because IDs repeat across files."""
    st.session_state.setdefault("open_cases", {})[dataset] = transaction_id


def opened_case(dataset):
    return st.session_state.get("open_cases", {}).get(dataset)


def current():
    """Everything a page needs about the data on screen."""
    upload = st.session_state.get("upload")
    if upload:
        df, dataset = upload["df"].copy(), upload["dataset"]
        bundle, name = upload["bundle"], upload["name"]
    else:
        df, dataset = _test_period(_stamp(RESULTS / "transactions.parquet"))
        df = df.copy()
        bundle, name = _summary(_stamp(QUICKSTART)), "Test period"
    reference = bundle["reference_scores"]
    threshold = alert_threshold(reference, budget() / 100)
    df["suspicion"] = suspicion(reference, df["raw_score"].to_numpy())
    df["alert"] = df["raw_score"] > threshold
    df["level"] = risk_levels(df["suspicion"], df["alert"])
    saved = load_decisions(dataset)
    df["status"] = np.where(df["alert"], "Open", "Passed")
    if saved:
        df["status"] = df["id"].map({k: v["status"] for k, v in saved.items()}).fillna(df["status"])
    df = df.sort_values("raw_score", ascending=False, ignore_index=True)
    return {
        "df": df,
        "alerts": df[df["alert"]],
        "bundle": bundle,
        "threshold": threshold,
        "labelled": "Class" in df,
        "name": name,
        "dataset": dataset,
        "decisions": saved,
    }


def feature_deviations(data, rows):
    return deviations(data["bundle"], rows)
