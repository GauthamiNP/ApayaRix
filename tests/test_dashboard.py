import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from dashboard import state, ui
from apayarix.api import app
from apayarix.pipeline import load_quickstart, score
from apayarix.store import fingerprint

VIEWS = ["overview", "monitor", "analysis", "insights", "investigation", "roadmap"]


def open_view(name, **session):
    at = AppTest.from_string(f"from dashboard.views import {name}\n{name}.render()", default_timeout=60)
    for key, value in session.items():
        at.session_state[key] = value
    return at.run()


def unlabelled_upload():
    bundle = load_quickstart(state.QUICKSTART, with_model=False)
    df = pd.read_parquet(state.RESULTS / "transactions.parquet").head(400).drop(columns="Class")
    return {"df": df, "name": "mine.csv", "dataset": fingerprint(df), "bundle": bundle}


@pytest.mark.parametrize("name", VIEWS)
@pytest.mark.parametrize("budget", [0.1, 1.0])
def test_every_page_opens(name, budget):
    assert not open_view(name, budget=budget).exception


@pytest.mark.parametrize("name", VIEWS)
def test_every_page_opens_without_fraud_labels(name):
    assert not open_view(name, upload=unlabelled_upload()).exception


def test_whole_app_opens():
    assert not AppTest.from_file(str(state.ROOT / "app.py"), default_timeout=60).run().exception


def test_monitor_search_with_no_match():
    at = open_view("monitor")
    at.text_input[0].set_value("nothing like this").run()
    assert not at.exception


def decide(at, status, note):
    at.radio[0].set_value(status)
    at.text_area[0].set_value(note)
    at.button[0].click().run()
    assert not at.exception


def test_decision_survives_a_new_session():
    at = open_view("investigation")
    decide(at, "Under review", "Called the customer")
    again = open_view("investigation")
    assert (again.radio[0].value, again.text_area[0].value) == ("Under review", "Called the customer")


def test_files_with_the_same_name_do_not_share_decisions():
    first, second = unlabelled_upload(), unlabelled_upload()
    second["df"] = second["df"].assign(Amount=second["df"]["Amount"] + 1)
    second["dataset"] = fingerprint(second["df"])
    assert first["name"] == second["name"]

    at = open_view("investigation", upload=first)
    decide(at, "Confirmed fraud", "Only in the first file")
    at.session_state["upload"] = second  # same session, same file name, same transaction IDs
    at.run()
    assert (at.radio[0].value, at.text_area[0].value) == ("Open", "")
    at.session_state["upload"] = {**first, "name": "renamed.csv"}
    at.run()
    assert (at.radio[0].value, at.text_area[0].value) == ("Confirmed fraud", "Only in the first file")


def test_api_and_dashboard_share_decisions():
    at = open_view("investigation")
    case = at.selectbox[0].value
    decide(at, "Cleared", "Seen in both")
    assert TestClient(app).get(f"/transactions/{case}").json()["decision"]["note"] == "Seen in both"


def test_quickstart_matches_the_trained_results():
    shipped = pd.read_parquet(state.RESULTS / "transactions.parquet").head(300)
    scored = score(load_quickstart(state.QUICKSTART), shipped).sort_index()
    np.testing.assert_allclose(scored["raw_score"], shipped["raw_score"], rtol=1e-4)


def test_dashboard_does_not_load_torch():
    """PyTorch next to scikit-learn can crash the dashboard on a Mac."""
    code = (
        "import sys\n"
        "from streamlit.testing.v1 import AppTest\n"
        "assert not AppTest.from_file('app.py', default_timeout=60).run().exception\n"
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=state.ROOT)


def test_labels():
    assert ui.clock(86400 + 16 * 3600 + 20 * 60) == "Day 2, 16:20"
    assert ui.period(0, 3600) == "Day 1, 00:00 to 01:00"
    assert ui.percent(99.999) == "99.99+"
