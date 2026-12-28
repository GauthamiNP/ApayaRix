import numpy as np
import streamlit as st

from dashboard import state, ui

SHOWN = 1000
SORTS = {"Most suspicious": ("raw_score", False), "Newest": ("Time", False), "Largest amount": ("Amount", False)}


def render():
    data = state.current()
    df = data["df"]

    with ui.panel("filters"):
        a, b, c, d = st.columns([1.5, 1.4, 1.6, 1.1])
        search = a.text_input("Search by transaction ID", placeholder="TXN-227000")
        levels = b.multiselect("Risk level", ["High", "Medium", "Low"], placeholder="All levels")
        statuses = c.multiselect("Status", [*state.STATUSES, "Passed"], placeholder="All statuses")
        order = d.selectbox("Sort by", list(SORTS))
        e, f, _ = st.columns([1.5, 1.4, 2.7])
        low = e.number_input("Lowest amount", min_value=0.0, value=0.0, step=10.0)
        high = f.number_input("Highest amount", min_value=0.0, value=None, step=10.0, placeholder="No limit")

    view = df[df["Amount"] >= low]
    if high is not None:
        view = view[view["Amount"] <= high]
    if search.strip():
        view = view[view["id"].str.contains(search.strip(), case=False, regex=False)]
    if levels:
        view = view[view["level"].isin(levels)]
    if statuses:
        view = view[view["status"].isin(statuses)]
    column, ascending = SORTS[order]
    view = view.sort_values(column, ascending=ascending, ignore_index=True)

    left, right = st.columns([2.2, 1])
    with left, ui.panel("table"):
        note = f"{len(view):,} match"
        if len(view) > SHOWN:
            note += f", showing the first {SHOWN:,}"
        ui.heading("Transactions", f"{note}. Tick a row to see its details.")
        table = view.head(SHOWN)
        table = table.assign(
            when=table["Time"].map(ui.clock),
            # Cut, not rounded, so that nothing looks like a certain 100.
            suspicion=(np.floor(table["suspicion"] * 100) / 100).clip(upper=99.99),
        )
        picked = st.dataframe(
            table[["id", "suspicion", "level", "Amount", "status", "when"]],
            hide_index=True, width="stretch", height=520, on_select="rerun", selection_mode="single-row",
            column_config={
                "id": "Transaction",
                "suspicion": st.column_config.ProgressColumn(
                    "Suspicion", min_value=0, max_value=100, format="%.2f",
                    help="Percent of past transactions that looked less unusual than this one"),
                "level": "Risk", "status": "Status", "when": "Time",
                "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            },
        )
        saved = data["decisions"]
        export = view.assign(note=view["id"].map({k: v["note"] for k, v in saved.items()}).astype(object).fillna(""))
        st.download_button(
            "Export these transactions",
            export[["id", "Time", "Amount", "suspicion", "level", "status", "note"]].to_csv(index=False),
            "apayarix_transactions.csv", "text/csv", icon=":material/download:",
        )

    with right, ui.panel("details"):
        ui.heading("Transaction analysis")
        rows = [i for i in picked.selection.rows if i < len(table)]
        if table.empty:
            st.caption("Nothing matches these filters.")
            return
        row = table.iloc[rows[0] if rows else 0]
        ui.risk_box(view.loc[row.name])
        items = [("Transaction", row["id"]), ("Amount", f"{row['Amount']:,.2f}"), ("Time", row["when"]), ("Status", row["status"])]
        ui.facts(items)
        z = state.feature_deviations(data, table.loc[[row.name]]).iloc[0]
        top = z.reindex(z.abs().sort_values(ascending=False).index).head(4)
        st.html('<div class="tp-note" style="margin-bottom:.4rem">Oddest features, in deviations from normal</div>'
                + " ".join(ui.pill(f"{name} {value:+.1f}", "orange") for name, value in top.items()))
        if st.button("Investigate", type="primary", width="stretch", icon=":material/search:"):
            state.open_case(data["dataset"], row["id"])
            ui.open_page("investigation")
