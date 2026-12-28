import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from dashboard import charts, state, ui

EDGES = [0, 1, 10, 50, 100, 500, 1000, np.inf]
LABELS = ["Under 1", "1 to 10", "10 to 50", "50 to 100", "100 to 500", "500 to 1,000", "1,000 and over"]


def render():
    data = state.current()
    df, alerts = data["df"], data["alerts"]
    levels = df["level"].value_counts()
    ui.kpis([
        ("High risk", f"{levels.get('High', 0):,}", "Above the alert line", "gpp_maybe", "red"),
        ("Medium risk", f"{levels.get('Medium', 0):,}", f"Suspicion of {state.MEDIUM} or more", "warning", "orange"),
        ("Low risk", f"{levels.get('Low', 0):,}", "Everyday activity", "check_circle", "green"),
        ("Typical alert", f"{alerts['Amount'].median():,.2f}" if len(alerts) else "None",
         f"Median amount. All transactions: {df['Amount'].median():,.2f}", "payments", "cyan"),
    ])

    with ui.panel("risk"):
        note = "Fraud and normal are each shown as a share of their own group, because fraud is so rare."
        ui.heading("Risk distribution", note if data["labelled"] else "How unusual the transactions are")
        st.altair_chart(charts.risk_distribution(df, data["threshold"], data["labelled"]), theme=None)

    left, right = st.columns(2)
    band = pd.cut(df["Amount"], EDGES, labels=LABELS, right=False)
    with left, ui.panel("amounts"):
        ui.heading("Alert rate by amount", "Alerts for every 1,000 transactions of that size")
        rate = df.groupby(band, observed=False)["alert"].agg(["sum", "count"]).reset_index()
        rate = rate[rate["count"] > 0].rename(columns={"Amount": "band"})
        rate["per_1000"] = 1000 * rate["sum"] / rate["count"]
        rate["band"] = rate["band"].astype(str)
        st.altair_chart(charts.hbar(rate, "band", "per_1000", "Alerts per 1,000", [
            alt.Tooltip("band:N", title="Amount"), alt.Tooltip("per_1000:Q", title="Alerts per 1,000", format=".1f"),
            alt.Tooltip("sum:Q", title="Alerts"), alt.Tooltip("count:Q", title="Transactions", format=",")]),
            theme=None)
    with right, ui.panel("features"):
        ui.heading("What stands out in alerts", "Typical distance from normal, in standard deviations")
        if len(alerts):
            z = state.feature_deviations(data, alerts).abs().median().sort_values(ascending=False).head(8)
            top = z.rename_axis("feature").reset_index(name="distance")
            st.altair_chart(charts.hbar(top, "feature", "distance", "Median distance across alerts", [
                alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("distance:Q", title="Deviations", format=".1f")]),
                theme=None)
            st.caption("V1 to V28 were anonymised by the bank, so their real meaning is not public.")
        else:
            st.caption("No alerts at this budget.")
