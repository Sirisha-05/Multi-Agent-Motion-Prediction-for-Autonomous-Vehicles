"""Midnight Titanium UI theme tokens, CSS, and presentation helpers for MOBI-05."""

from __future__ import annotations

import html
import streamlit as st

MIDNIGHT_TITANIUM: dict[str, str] = {
    "bg_main": "#0B1120",
    "bg_sidebar": "#101B2D",
    "surface": "#121F33",
    "card": "#17263B",
    "elevated": "#1D3048",
    "accent_primary": "#38BDF8",
    "accent_secondary": "#2DD4BF",
    "accent_highlight": "#60A5FA",
    "text_primary": "#F1F5F9",
    "text_secondary": "#B6C4D6",
    "text_muted": "#91A2B8",
    "border": "#2A3C53",
    "success": "#34D399",
    "warning": "#FBBF24",
    "error": "#FB7185",
}

MODE_COLORS: list[str] = [
    "#38BDF8",  # Mode rank 0: Cyan
    "#2DD4BF",  # Mode rank 1: Teal
    "#A78BFA",  # Mode rank 2: Violet
    "#F59E0B",  # Mode rank 3: Amber
    "#F472B6",  # Mode rank 4: Rose
    "#60A5FA",  # Mode rank 5: Blue
]

FONT_STACK = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'

_TONE_COLORS: dict[str, tuple[str, str]] = {
    "cyan": ("#38BDF8", "rgba(56, 189, 248, 0.14)"),
    "teal": ("#2DD4BF", "rgba(45, 212, 191, 0.14)"),
    "success": ("#34D399", "rgba(52, 211, 153, 0.14)"),
    "warning": ("#FBBF24", "rgba(251, 191, 36, 0.14)"),
    "error": ("#FB7185", "rgba(251, 113, 133, 0.14)"),
    "muted": ("#91A2B8", "rgba(145, 162, 184, 0.14)"),
}


def inject_midnight_titanium_css() -> None:
    """Inject Midnight Titanium dark laboratory CSS without external font downloads."""
    c = MIDNIGHT_TITANIUM
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"], .stApp {{
            font-family: {FONT_STACK};
            color: {c["text_primary"]};
        }}

        .stApp {{
            background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.06), transparent 42%),
                        linear-gradient(180deg, {c["bg_main"]} 0%, #090E1B 100%);
        }}

        /* Balanced full-width main container spacing (clears Streamlit top header bar) */
        .block-container,
        div[data-testid="stMainBlockContainer"] {{
            padding-top: 3.6rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2.25rem !important;
            padding-right: 2.25rem !important;
            max-width: 100% !important;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {c["bg_sidebar"]};
            border-right: 1px solid {c["border"]};
        }}

        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.5rem;
            padding-left: 1.15rem;
            padding-right: 1.15rem;
        }}

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label {{
            color: {c["text_primary"]};
        }}

        /* Sidebar navigation radio styling */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.3rem;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.48rem 0.72rem;
            margin: 0;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: {c["card"]};
            border-color: {c["border"]};
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: {c["elevated"]};
            border-color: {c["accent_primary"]};
            box-shadow: inset 3px 0 0 {c["accent_primary"]};
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
            color: {c["text_secondary"]};
            font-size: 0.9rem;
            font-weight: 500;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: {c["text_primary"]};
            font-weight: 600;
        }}

        /* Headings */
        h1, [data-testid="stHeading"] h1 {{
            color: {c["text_primary"]} !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            font-size: 1.95rem !important;
            margin-bottom: 0.2rem !important;
        }}

        h2, h3, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {{
            color: {c["text_primary"]} !important;
            font-weight: 600 !important;
            letter-spacing: -0.01em;
        }}

        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {c["text_secondary"]} !important;
            font-size: 0.94rem !important;
        }}

        /* Metric cards */
        div[data-testid="stMetric"] {{
            background-color: {c["card"]};
            border: 1px solid {c["border"]};
            border-radius: 14px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.22);
        }}

        div[data-testid="stMetricLabel"] p {{
            color: {c["text_secondary"]} !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            white-space: normal !important;
        }}

        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div {{
            color: {c["text_primary"]} !important;
            font-size: 1.22rem !important;
            font-weight: 700 !important;
            white-space: normal !important;
            overflow: visible !important;
            overflow-wrap: anywhere !important;
            text-overflow: unset !important;
        }}

        div[data-testid="stMetricDelta"],
        div[data-testid="stMetricDelta"] > div {{
            color: {c["accent_secondary"]} !important;
            font-size: 0.8rem !important;
            white-space: normal !important;
        }}

        /* Tabs */
        div[data-baseweb="tab-list"] {{
            gap: 0.5rem;
            border-bottom: 1px solid {c["border"]};
            padding-bottom: 0.25rem;
        }}

        button[data-baseweb="tab"] {{
            background-color: {c["surface"]} !important;
            color: {c["text_secondary"]} !important;
            border: 1px solid {c["border"]} !important;
            border-radius: 10px 10px 0 0 !important;
            padding: 0.5rem 1rem !important;
            font-weight: 500 !important;
        }}

        button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: {c["elevated"]} !important;
            color: {c["accent_primary"]} !important;
            border-color: {c["accent_primary"]} !important;
            font-weight: 600 !important;
        }}

        /* Inputs, selectboxes, radios */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > input {{
            background-color: {c["card"]} !important;
            border-color: {c["border"]} !important;
            color: {c["text_primary"]} !important;
            border-radius: 10px !important;
        }}

        /* Buttons & Download buttons */
        .stButton > button, .stDownloadButton > button {{
            background-color: {c["elevated"]};
            color: {c["text_primary"]};
            border: 1px solid {c["accent_primary"]};
            border-radius: 10px;
            font-weight: 600;
            padding: 0.45rem 1rem;
            transition: all 0.15s ease;
        }}

        .stButton > button:hover, .stDownloadButton > button:hover {{
            background-color: {c["accent_primary"]};
            color: {c["bg_main"]};
            border-color: {c["accent_primary"]};
        }}

        /* DataFrames & Expanders */
        div[data-testid="stDataFrame"] {{
            background-color: {c["surface"]};
            border: 1px solid {c["border"]};
            border-radius: 12px;
            overflow: hidden;
        }}

        details[data-testid="stExpander"] {{
            background-color: {c["surface"]};
            border: 1px solid {c["border"]};
            border-radius: 12px;
        }}

        details[data-testid="stExpander"] summary {{
            color: {c["text_primary"]} !important;
            font-weight: 600;
        }}

        /* Plotly container framing */
        div[data-testid="stPlotlyChart"] {{
            background-color: {c["surface"]};
            border: 1px solid {c["border"]};
            border-radius: 14px;
            padding: 0.45rem;
        }}

        /* Horizontal rule */
        hr {{
            border-color: {c["border"]};
            margin: 1.25rem 0;
        }}

        /* Custom Midnight Titanium components */
        .mt-badge {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }}

        .mt-card {{
            background-color: {c["card"]};
            border: 1px solid {c["border"]};
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            min-height: 215px;
            height: 100%;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
            overflow-wrap: break-word;
            word-break: normal;
        }}

        .mt-card-title {{
            color: {c["text_primary"]};
            font-size: 0.98rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }}

        .mt-card-body {{
            color: {c["text_secondary"]};
            font-size: 0.88rem;
            line-height: 1.5;
        }}

        .mt-section-header {{
            margin-top: 1.15rem;
            margin-bottom: 0.65rem;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid {c["border"]};
        }}

        .mt-section-title {{
            color: {c["text_primary"]};
            font-size: 1.14rem;
            font-weight: 650;
            margin: 0;
        }}

        .mt-section-sub {{
            color: {c["text_muted"]};
            font-size: 0.86rem;
            margin-top: 0.15rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    badge: str | None = None,
    badge_tone: str = "cyan",
) -> None:
    """Render a consistent Midnight Titanium page header using st.title for AppTest compatibility."""
    if badge:
        fg, bg = _TONE_COLORS.get(badge_tone, _TONE_COLORS["cyan"])
        st.markdown(
            f'<span class="mt-badge" style="color:{fg}; background:{bg}; border:1px solid {fg}44;">'
            f"{html.escape(badge)}</span>",
            unsafe_allow_html=True,
        )
    st.title(title)
    st.caption(subtitle)


def render_section_header(title: str, subtitle: str | None = None) -> None:
    """Render a clean Midnight Titanium section divider header."""
    sub_html = f'<div class="mt-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="mt-section-header"><div class="mt-section-title">{html.escape(title)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_provenance_card(
    title: str,
    tag: str,
    body_html: str,
    tone: str = "cyan",
) -> None:
    """Render a high-contrast Midnight Titanium card with colored accent border."""
    fg, bg = _TONE_COLORS.get(tone, _TONE_COLORS["cyan"])
    st.markdown(
        f"""
        <div class="mt-card" style="border-top: 3px solid {fg};">
            <span class="mt-badge" style="color:{fg}; background:{bg}; border:1px solid {fg}44;">{html.escape(tag)}</span>
            <div class="mt-card-title">{html.escape(title)}</div>
            <div class="mt-card-body">{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
