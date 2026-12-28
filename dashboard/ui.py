"""Look and feel: the stylesheet and the small HTML pieces every page shares."""

from html import escape
from pathlib import Path

import streamlit as st

LEVEL_COLOR = {"High": "red", "Medium": "orange", "Low": "green"}
HEX = {"red": "#f0405c", "orange": "#f39a2d", "green": "#1fc98a", "cyan": "#27bfe6", "violet": "#9184ff"}


def apply_style():
    css = (Path(__file__).parent / "style.css").read_text()
    st.html(f"<style>{css}</style>")


def panel(key):
    """A dark card. The stylesheet finds it by its key."""
    return st.container(key=f"panel_{key}", height="stretch")


def heading(text, note=""):
    note = f'<div class="tp-note">{escape(note)}</div>' if note else ""
    st.html(f'<div class="tp-h">{escape(text)}</div>{note}')


def legend(items):
    """items: (label, color, dashed). For charts whose lines share one panel heading."""
    st.html('<div class="tp-legend">' + "".join(
        f'<span><i style="border-top:2px {"dashed" if dashed else "solid"} {HEX[color]}"></i>{escape(label)}</span>'
        for label, color, dashed in items
    ) + "</div>")


def pill(text, color):
    return f'<span class="tp-pill tp-{color}">{escape(text)}</span>'


def kpis(cards):
    """cards: (label, value, note, icon, color). The first card is the highlighted one."""
    html = ""
    for i, (label, value, note, icon, color) in enumerate(cards):
        html += (
            f'<div class="tp-kpi{" hero" if i == 0 else ""}"><div>'
            f'<div class="tp-label">{escape(label)}</div><div class="tp-value">{escape(value)}</div>'
            f'<div class="tp-note">{escape(note)}</div></div>'
            f'<span class="tp-icon tp-{color}" aria-hidden="true">{icon}</span></div>'
        )
    st.html(f'<div class="tp-kpis">{html}</div>')


def tiles(items):
    """items: (value, label, color)."""
    st.html('<div class="tp-tiles">' + "".join(
        f'<div class="tp-tile {color}"><b>{escape(value)}</b><span class="tp-note">{escape(label)}</span></div>'
        for value, label, color in items
    ) + "</div>")


def bars(rows):
    """rows: (label, value text, share from 0 to 1, color)."""
    st.html("".join(
        f'<div class="tp-barrow"><div><span>{escape(label)}</span><b>{escape(value)}</b></div>'
        f'<div class="tp-track"><i style="width:{100 * share:.1f}%;background:{HEX[color]}"></i></div></div>'
        for label, value, share, color in rows
    ))


def clock(seconds):
    """Time counts from the first transaction in the data, so days are numbered, not dated."""
    seconds = int(seconds)
    return f"Day {seconds // 86400 + 1}, {seconds % 86400 // 3600:02d}:{seconds % 3600 // 60:02d}"


def period(start, end):
    """A time range, without repeating the day when both ends share it."""
    start, end = clock(start), clock(end)
    same_day = start.split(",")[0] == end.split(",")[0]
    return f"{start} to {end.split(', ')[1] if same_day else end}"


def percent(value):
    """Suspicion score as text. Never rounds up to a perfect 100."""
    return "99.99+" if value > 99.99 else f"{value:.2f}" if value > 99 else f"{value:.1f}"


def risk_box(row):
    color = LEVEL_COLOR[row["level"]]
    advice = {
        "High": "Above the alert line. Review this one.",
        "Medium": "Unusual, but below the alert line.",
        "Low": "Looks like everyday activity.",
    }[row["level"]]
    st.html(
        f'<div class="tp-risk {color}"><div class="top"><span>{row["level"]} risk</span>'
        f'<b>{percent(row["suspicion"])}</b></div>'
        f'<div class="tp-track"><i style="width:{row["suspicion"]:.1f}%;background:{HEX[color]}"></i></div>'
        f'<div class="tp-note" style="margin-top:.5rem">{advice}</div></div>'
    )


def facts(items):
    st.html('<div class="tp-facts">' + "".join(
        f'<div><div class="tp-note">{escape(label)}</div><b>{escape(str(value))}</b></div>'
        for label, value in items
    ) + "</div>")


def open_page(name):
    """Go to another page. Does nothing when a page runs on its own, as in the tests."""
    page = st.session_state.get("pages", {}).get(name)
    if page is not None:
        st.switch_page(page)
