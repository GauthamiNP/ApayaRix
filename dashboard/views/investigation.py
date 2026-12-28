import sqlite3

import streamlit as st

from dashboard import charts, state, ui


def render():
    data = state.current()
    df = data["df"].set_index("id", drop=False)
    options = list(data["alerts"]["id"].head(300)) or list(df["id"].head(20))
    dataset = data["dataset"]
    case = state.opened_case(dataset)
    if case in df.index and case not in options:
        options.insert(0, case)

    chosen = st.selectbox(
        "Transaction", options, index=options.index(case) if case in options else 0,
        format_func=lambda i: f"{i}   |   {df.at[i, 'Amount']:,.2f}   |   {ui.clock(df.at[i, 'Time'])}   |   {df.at[i, 'status']}",
        help="Lists alerts, most suspicious first. Open any other transaction from the Transaction Monitor.",
    )
    state.open_case(dataset, chosen)
    row = df.loc[chosen]
    z = state.feature_deviations(data, df.loc[[chosen]]).iloc[0]
    top = z.reindex(z.abs().sort_values(ascending=False).index).head(10)

    left, right = st.columns([1, 1.7])
    with left, ui.panel("case"):
        ui.heading("Risk assessment")
        ui.risk_box(row)
        larger = (df["Amount"] < row["Amount"]).mean()
        items = [
            ("Transaction", row["id"]), ("Amount", f"{row['Amount']:,.2f}"),
            ("Time", ui.clock(row["Time"])), ("Larger than", f"{min(100 * larger, 99.9):.1f}% of amounts"),
            ("Detector score", f"{row['raw_score']:.2f}"), ("Alert line", f"{data['threshold']:.2f}"),
        ]
        ui.facts(items)
        if data["labelled"]:
            with st.expander("Show the actual outcome"):
                st.html(ui.pill("Actual fraud", "red") if row["Class"] == 1 else ui.pill("Normal transaction", "green"))
    with right, ui.panel("indicators"):
        odd = int((z.abs() > 3).sum())
        ui.heading("Anomaly indicators", f"{odd} of {len(z)} features are more than 3 standard deviations from normal")
        st.altair_chart(charts.indicators(list(top.index), top.to_numpy()), theme=None)
        st.caption("These show which inputs look strange. They are not the detector's own reasoning.")

    with ui.panel("decision"):
        ui.heading("Decision", "Saved on this computer. You can export decisions from the Transaction Monitor.")
        saved = data["decisions"].get(chosen, {"status": "Open", "note": ""})
        key = f"{dataset}_{chosen}"  # the same ID in another file must not reuse these fields
        with st.form(f"decision_{key}", border=False):
            status = st.radio("Status", state.STATUSES, index=state.STATUSES.index(saved["status"]), horizontal=True,
                              key=f"status_{key}")
            note = st.text_area("Analyst notes", saved["note"], placeholder="What did you find?", max_chars=5000,
                                key=f"note_{key}")
            if st.form_submit_button("Save decision", type="primary"):
                try:
                    state.save_decision(dataset, chosen, status, note)
                except (sqlite3.Error, OSError) as error:
                    st.error(f"The decision could not be saved. {error}")
                else:
                    st.toast(f"Saved {chosen} as {status.lower()}")
                    st.rerun()
