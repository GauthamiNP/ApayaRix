"""Altair charts in the dashboard's colours."""

import altair as alt
import numpy as np
import pandas as pd

RED, ORANGE, BLUE, GRAY = "#f0405c", "#d9861a", "#3d8bf0", "#6b7380"
INK, MUTED, GRID = "#f2f4f7", "#949ca8", "#20252d"
CLOCK = "format(floor(datum.value/3600)%24,'02')+':'+format(floor(datum.value%3600/60),'02')"


def _finish(chart, height):
    return (
        chart.properties(height=height, background="transparent")
        .configure(font="Source Sans, Source Sans Pro, sans-serif")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID,
            ticks=False, labelPadding=8, titleFontWeight="normal", labelLimit=240,
        )
        .configure_legend(labelColor=INK, title=None, orient="top", symbolType="circle")
    )


def _bin_seconds(span):
    steps = [60, 300, 900, 1800, 3600, 7200, 21600, 86400]
    return next((s for s in steps if span / s <= 20), steps[-1])


def timeline(df, labelled):
    """Alerts, and confirmed fraud where known, over time."""
    step = _bin_seconds(df["Time"].max() - df["Time"].min())
    slot = (df["Time"] // step * step).astype(int)
    slots = np.arange(slot.min(), slot.max() + step, step)
    series = {"Alerts": df["alert"]}
    if labelled:
        series["Actual fraud"] = df["Class"] == 1
    long = pd.concat([
        pd.DataFrame({
            "time": slots, "series": name,
            "count": flag.groupby(slot).sum().reindex(slots, fill_value=0).to_numpy(),
        })
        for name, flag in series.items()
    ])
    long["when"] = [f"Day {t // 86400 + 1}, {t % 86400 // 3600:02d}:{t % 3600 // 60:02d}" for t in long["time"]]
    color = alt.Color("series:N", scale=alt.Scale(domain=list(series), range=[RED, ORANGE][: len(series)]), legend=None)
    if len(series) == 1:
        color = alt.value(RED)
    base = alt.Chart(long).encode(
        x=alt.X("time:Q", title=None, scale=alt.Scale(nice=False, zero=False),
                axis=alt.Axis(labelExpr=CLOCK, grid=False, values=list(slots[:: max(1, len(slots) // 7)]))),
        y=alt.Y("count:Q", title=f"Per {step // 60} minutes", axis=alt.Axis(tickMinStep=1), stack=None),
        color=color,
        tooltip=[alt.Tooltip("when:N", title="From"), alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("count:Q", title="Transactions")],
    )
    area = base.mark_area(opacity=0.14, interpolate="monotone")
    # The dashes tell the two lines apart without relying on red against orange.
    dash = alt.StrokeDash("series:N", legend=None,
                          scale=alt.Scale(domain=["Alerts", "Actual fraud"], range=[[1, 0], [5, 3]]))
    line = base.mark_line(strokeWidth=2, interpolate="monotone").encode(strokeDash=dash)
    points = base.mark_point(size=70, opacity=0, filled=True)
    return _finish(area + line + points, 385)


def risk_distribution(df, threshold, labelled):
    """Share of each group at every detector score, on a log scale."""
    score = np.log10(df["raw_score"].clip(lower=1e-6))
    low, high = score.quantile(0.001), score.max()
    edges = np.linspace(low, high + 1e-6, 41)
    groups = {"All transactions": np.ones(len(df), bool)}
    if labelled:
        groups = {"Actual fraud": (df["Class"] == 1).to_numpy(), "Normal": (df["Class"] == 0).to_numpy()}
    parts = []
    for name, mask in groups.items():
        if mask.any():
            counts, _ = np.histogram(score[mask].clip(lower=low), edges)
            parts.append(pd.DataFrame({
                "start": 10 ** edges[:-1], "end": 10 ** edges[1:], "group": name,
                "share": counts / mask.sum(), "count": counts,
            }))
    colors = {"Actual fraud": ORANGE, "Normal": BLUE, "All transactions": BLUE}
    chart = alt.Chart(pd.concat(parts)).mark_bar(opacity=0.75).encode(
        x=alt.X("start:Q", scale=alt.Scale(type="log", nice=False), title="Detector score (log scale)",
                axis=alt.Axis(grid=False, format="~g", tickCount=6)),
        x2="end:Q",
        y=alt.Y("share:Q", title="Share of group", axis=alt.Axis(format="%"), stack=None),
        y2=alt.datum(0),
        color=alt.Color("group:N", scale=alt.Scale(domain=list(groups), range=[colors[g] for g in groups])),
        tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("start:Q", title="Score from", format=".2f"),
                 alt.Tooltip("end:Q", title="to", format=".2f"),
                 alt.Tooltip("count:Q", title="Transactions", format=",")],
    )
    line = pd.DataFrame({"x": [threshold], "text": ["Alert line"]})
    rule = alt.Chart(line).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="x:Q")
    label = alt.Chart(line).mark_text(color=INK, align="left", dx=6, dy=6, baseline="top").encode(
        x="x:Q", y=alt.value(0), text="text:N")
    return _finish(chart + rule + label, 300)


def hbar(df, label, value, title, tooltip, fmt=".1f", height=300, color=RED):
    """Horizontal bars, largest first, with the value written at the end of each bar."""
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelColor=INK, grid=False)),
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domainMin=0, padding=0)),
        tooltip=tooltip,
    )
    bars = base.mark_bar(color=color, height=14, cornerRadiusEnd=4)
    text = base.mark_text(align="left", dx=6, color=INK).encode(text=alt.Text(f"{value}:Q", format=fmt))
    return _finish(bars + text, height)


def model_comparison(models):
    rows = pd.DataFrame([
        {"model": name, "pr_auc": m["test"]["pr_auc"], "low": m["test_pr_auc_95"][0], "high": m["test_pr_auc_95"][1],
         "kind": "Learns from fraud labels" if m["supervised"] else "Anomaly detection"}
        for name, m in models.items()
    ]).sort_values("pr_auc", ascending=False)
    rows["text"] = rows["pr_auc"].map("{:.2f}".format)
    base = alt.Chart(rows).encode(y=alt.Y("model:N", sort=None, title=None, axis=alt.Axis(labelColor=INK, grid=False)))
    tooltip = ["model:N", alt.Tooltip("pr_auc:Q", title="PR-AUC", format=".3f"),
               alt.Tooltip("low:Q", title="95% range from", format=".2f"), alt.Tooltip("high:Q", title="to", format=".2f")]
    bars = base.mark_bar(height=14, cornerRadiusEnd=4).encode(
        x=alt.X("pr_auc:Q", title="PR-AUC on the test period (thin line: 95% range)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["Anomaly detection", "Learns from fraud labels"], range=[RED, GRAY])),
        tooltip=tooltip,
    )
    span = base.mark_rule(color=INK).encode(x="low:Q", x2="high:Q", tooltip=tooltip)
    text = base.mark_text(align="left", dx=8, color=INK).encode(x="high:Q", text="text:N")
    return _finish(bars + span + text, 330)


def pr_curves(models, names):
    rows = pd.DataFrame([
        {"model": name, "recall": r, "precision": p} for name in names for r, p in models[name]["pr_curve"]
    ])
    chart = alt.Chart(rows).encode(
        x=alt.X("recall:Q", title="Recall: share of all fraud caught", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5)),
        y=alt.Y("precision:Q", title="Precision: share of alerts that are fraud", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color("model:N", scale=alt.Scale(domain=names, range=[RED, ORANGE, BLUE][: len(names)]),
                        legend=alt.Legend(labelLimit=260, columns=2)),
        tooltip=["model:N", alt.Tooltip("recall:Q", format=".0%", title="Recall"),
                 alt.Tooltip("precision:Q", format=".0%", title="Precision")],
    )
    dash = alt.StrokeDash("model:N", legend=None, scale=alt.Scale(domain=names, range=[[1, 0], [6, 3], [2, 2]][: len(names)]))
    lines = chart.mark_line(strokeWidth=2).encode(strokeDash=dash)
    return _finish(lines + chart.mark_point(size=60, opacity=0, filled=True), 330)


def indicators(features, values):
    """How far one transaction's features sit from normal, in either direction."""
    rows = pd.DataFrame({"feature": features, "z": values})
    rows["side"] = np.where(rows["z"] > 0, "Higher than normal", "Lower than normal")
    chart = alt.Chart(rows).mark_bar(height=14, cornerRadiusEnd=4).encode(
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelColor=INK, grid=False)),
        x=alt.X("z:Q", title="Standard deviations from normal"),
        color=alt.Color("side:N", scale=alt.Scale(domain=["Lower than normal", "Higher than normal"], range=[BLUE, RED])),
        tooltip=["feature:N", alt.Tooltip("z:Q", format="+.1f", title="Deviations from normal"), alt.Tooltip("side:N", title="Direction")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
    return _finish(chart + zero, 320)
