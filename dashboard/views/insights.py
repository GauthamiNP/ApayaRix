import pandas as pd
import streamlit as st

from dashboard import charts, state, ui


def render():
    results = state.metrics()
    models, chosen = results["models"], results["chosen"]
    test = results["split"]["test"]
    best_supervised = max((n for n in models if models[n]["supervised"]), key=lambda n: models[n]["test"]["pr_auc"])

    left, right = st.columns([1.15, 1])
    with left, ui.panel("compare"):
        ui.heading("Model comparison", f"Tested on {test['rows']:,} later transactions with {test['frauds']} frauds")
        st.altair_chart(charts.model_comparison(models), theme=None)
    with right, ui.panel("curves"):
        ui.heading("Precision-recall curves", "Higher and further right is better. Pick up to three models.")
        names = st.multiselect("Models", list(models), default=[chosen, best_supervised], max_selections=3,
                               label_visibility="collapsed")
        if names:
            st.altair_chart(charts.pr_curves(models, names), theme=None)

    left, right = st.columns([1, 1.3])
    with left, ui.panel("confusion"):
        ui.heading("Confusion matrix", f"Each model at its {100 * results['alert_rate']:g}% alert line, set before testing")
        name = st.selectbox("Model", list(models), index=list(models).index(chosen))
        m = models[name]["test"]
        false_alarms, missed = m["alerts"] - m["caught"], m["frauds"] - m["caught"]
        ui.tiles([
            (f"{m['caught']:,}", "Fraud, flagged", "green"),
            (f"{missed:,}", "Fraud, missed", "red"),
            (f"{false_alarms:,}", "Normal, flagged by mistake", "orange"),
            (f"{test['rows'] - m['frauds'] - false_alarms:,}", "Normal, passed", "gray"),
        ])
    with right, ui.panel("numbers"):
        ui.heading("All results", "PR-AUC is the fairest single number when fraud is this rare")
        table = pd.DataFrame([
            {"Model": n, "PR-AUC": r["test"]["pr_auc"], "ROC-AUC": r["test"]["roc_auc"], "Precision": r["test"]["precision"],
             "Recall": r["test"]["recall"], "F1": r["test"]["f1"], "Alerts": r["test"]["alerts"]}
            for n, r in models.items()
        ]).sort_values("PR-AUC", ascending=False)
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.2f") for c in ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"]})
        st.caption(
            f"The dashboard scores transactions with {chosen}, the best model that never learns from fraud labels. "
            "Models that do learn from labels are here to show what labels are worth."
        )
