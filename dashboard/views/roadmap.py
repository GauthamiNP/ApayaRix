from html import escape

import streamlit as st

from dashboard import ui

PLAN = [
    ("Done", "green", [
        ("Six-page dashboard", "Overview, monitor, analysis, insights, investigation and this roadmap."),
        ("Logistic regression baseline", "A simple model that learns from labels, to compare the detectors with."),
        ("Quick start", "Opens with real results before you train anything."),
        ("Saved decisions", "Analyst decisions and notes stay in a small database between visits."),
        ("API", "Other programs can score transactions and record decisions through FastAPI."),
    ]),
    ("Next", "orange", [
        ("Automatic checks", "Test every change on Linux and macOS with GitHub Actions. The workflow file is ready."),
        ("Learn from decisions", "Train the supervised model on confirmed fraud and cleared alerts."),
        ("Combine models", "Test whether a detector and a supervised model together catch more fraud."),
    ]),
    ("Later", "violet", [
        ("Live scoring", "Connect the API to a stream, so each transaction is scored as it arrives."),
        ("Drift alerts", "Warn when everyday behaviour changes and the model needs retraining."),
        ("Richer data", "Use merchant, location and customer history, which this dataset does not include."),
    ]),
]


def render():
    for column, (stage, color, items) in zip(st.columns(3), PLAN):
        with column, ui.panel(f"plan_{stage}"):
            st.html(ui.pill(stage, color) + "".join(
                f'<div class="tp-row"><div><b>{escape(name)}</b><div class="tp-note">{escape(text)}</div></div></div>'
                for name, text in items
            ))
