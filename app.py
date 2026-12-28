"""ApayaRix dashboard. Run with: python -m streamlit run app.py"""

import os

# One OpenMP thread is plenty here, and avoids crashes on Macs that have several OpenMP
# libraries installed. This has to run before scikit-learn is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import streamlit as st

from dashboard import state, ui
from dashboard.views import analysis, insights, investigation, monitor, overview, roadmap

SUBTITLES = {
    "Overview": "Transactions, fraud alerts and suspicious amounts",
    "Transaction Monitor": "Search and filter every transaction",
    "Fraud Analysis": "Risk distribution and suspicious patterns",
    "Model Insights": "How well each model finds fraud",
    "Investigation": "One transaction in detail",
    "Roadmap": "What is done and what could come next",
}

st.set_page_config(page_title="ApayaRix", page_icon=str(state.ROOT / "assets" / "icon.svg"), layout="wide")
ui.apply_style()
st.logo(state.ROOT / "assets" / "logo.svg", size="large", icon_image=state.ROOT / "assets" / "icon.svg")

pages = {
    "overview": st.Page(overview.render, title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
    "monitor": st.Page(monitor.render, title="Transaction Monitor", icon=":material/receipt_long:", url_path="monitor"),
    "analysis": st.Page(analysis.render, title="Fraud Analysis", icon=":material/bar_chart:", url_path="analysis"),
    "insights": st.Page(insights.render, title="Model Insights", icon=":material/insights:", url_path="insights"),
    "investigation": st.Page(investigation.render, title="Investigation", icon=":material/policy:", url_path="investigation"),
    "roadmap": st.Page(roadmap.render, title="Roadmap", icon=":material/map:", url_path="roadmap"),
}
st.session_state["pages"] = pages
page = st.navigation(list(pages.values()))

with st.sidebar:
    upload = st.file_uploader("Score your own CSV", type="csv", help="Needs the columns Time, V1 to V28 and Amount")
    try:
        state.use_upload(upload)
    except ValueError as error:
        st.error(f"That file could not be scored. {error}")
    st.caption(
        "Built-in data: [MLG-ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), "
        "under the [ODbL](https://opendatacommons.org/licenses/odbl/1-0/)"
    )

title, control = st.columns([3, 1], vertical_alignment="center")
with title:
    upload = st.session_state.get("upload")
    uploaded = upload and page.title != "Model Insights"  # that page always shows the test period
    source = ui.pill(upload["name"] if uploaded else "Test period", "cyan" if uploaded else "green")
    st.html(
        f'<div class="tp-title">{page.title} &nbsp;{source if page.title != "Roadmap" else ""}</div>'
        f'<div class="tp-sub">{SUBTITLES[page.title]}</div>'
    )
with control:
    if page.title not in ("Model Insights", "Roadmap"):
        st.segmented_control(
            "Alert budget", state.BUDGETS, default=state.budget(), format_func=lambda v: f"{v:g}%", key="budget_choice",
            help="Share of everyday transactions to flag. A bigger budget catches more fraud and raises more false alarms.",
        )
        st.session_state["budget"] = st.session_state["budget_choice"] or state.budget()

page.run()
