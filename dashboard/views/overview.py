import streamlit as st

from dashboard import charts, state, ui
from apayarix.evaluate import evaluate

BANDS = [(0, 10, "Under 10"), (10, 100, "10 to 100"), (100, 500, "100 to 500"), (500, float("inf"), "500 and over")]


def render():
    data = state.current()
    df, alerts = data["df"], data["alerts"]
    review = int((df["status"] == "Under review").sum())
    cards = [
        ("Suspicious amount", f"{alerts['Amount'].sum():,.0f}", f"of {df['Amount'].sum():,.0f} in total", "gpp_maybe", "red"),
        ("Transactions", f"{len(df):,}", ui.period(df["Time"].min(), df["Time"].max()), "credit_card", "cyan"),
        ("Fraud alerts", f"{len(alerts):,}", f"{100 * len(alerts) / len(df):.2f}% of transactions", "notifications_active", "orange"),
    ]
    if data["labelled"]:
        result = evaluate(df["Class"], df["raw_score"], data["threshold"]) if df["Class"].nunique() == 2 else None
        if result:
            cards.append(("Fraud caught", f"{result['caught']} of {result['frauds']}",
                          f"{result['recall']:.0%} detection rate", "verified_user", "green"))
    else:
        result = None
    cards.append(("Under review", f"{review}", "Set on the Investigation page", "schedule", "violet"))
    ui.kpis(cards)

    left, right = st.columns([2.1, 1])
    with left, ui.panel("timeline"):
        ui.heading("Detection timeline", "Alerts over time. Time counts from the first transaction in the data.")
        ui.legend([("Alerts", "red", False), ("Actual fraud", "orange", True)][: 2 if data["labelled"] else 1])
        st.altair_chart(charts.timeline(df, data["labelled"]), theme=None)
    with right, ui.panel("top"):
        ui.heading("Highest-risk transactions", "Most unusual first")
        rows = "".join(
            f'<div class="tp-row{" hot" if r.alert else ""}"><div><span class="tp-id">{r.id}</span>'
            f'<div class="tp-note">{ui.clock(r.Time)}</div></div><b>{r.Amount:,.2f}</b></div>'
            for r in df.head(5).itertuples()
        )
        st.html(rows)

    one, two, three = st.columns(3)
    with one, ui.panel("bands"):
        ui.heading("Alerts by amount", "How many alerts fall in each size")
        counts = [int(alerts["Amount"].between(a, b, inclusive="left").sum()) for a, b, _ in BANDS]
        ui.bars([
            (label, str(n), n / max(max(counts), 1), color)
            for (_, _, label), n, color in zip(BANDS, counts, ["red", "red", "red", "red"])
        ])
    with two, ui.panel("health"):
        if result:
            ui.heading("Model health", f"{data['bundle']['name']} on this data, at a {state.budget()}% alert budget")
        else:
            result = state.metrics()["models"][data["bundle"]["name"]]["test"]
            ui.heading("Model health", "From the test period, because this file has no fraud labels")
        ui.tiles([
            (f"{result['precision']:.0%}", "Precision", "green"),
            (f"{result['recall']:.0%}", "Recall", "cyan"),
            (f"{result['f1']:.2f}", "F1 score", "violet"),
            (f"{result['pr_auc']:.2f}", "PR-AUC", "orange"),
        ])
    with three, ui.panel("recent"):
        ui.heading("Latest alerts", "Newest first")
        latest = alerts.sort_values("Time", ascending=False).head(5)
        st.html("".join(
            f'<div class="tp-row"><span><span class="tp-pill tp-red">High</span> <span class="tp-id">{r.id}</span></span>'
            f"<b>{r.Amount:,.2f}</b></div>" for r in latest.itertuples()
        ) or '<div class="tp-note">No alerts at this budget.</div>')
