"""Visual identity for the TrustShield platform.

One place for the palette, the global CSS and the Plotly layout, so every page
looks the same and a colour is never invented twice.

The direction is a dark navy fintech console: charcoal surfaces, a single blue
and a single teal accent, and four risk colours that mean the same thing on
every page.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BACKGROUND = "#070d18"
SURFACE = "#0e1a2d"
SURFACE_RAISED = "#14243c"
BORDER = "#1d2f4a"

TEXT = "#e8eefc"
TEXT_MUTED = "#8fa3c0"
TEXT_FAINT = "#5f7595"

BLUE = "#3b82f6"
TEAL = "#2dd4bf"
INDIGO = "#818cf8"

# Risk severity colours. Shared by the tables, the charts and the badges so a
# colour always carries the same meaning.
RISK_COLOURS = {
    "Critical": "#f43f5e",
    "High": "#fb923c",
    "Medium": "#fbbf24",
    "Low": "#2dd4bf",
}
RISK_ORDER = ("Critical", "High", "Medium", "Low")

# Severity shown in the alert centre maps onto the same four colours.
SEVERITY_COLOURS = RISK_COLOURS

CHART_SEQUENCE = (BLUE, TEAL, INDIGO, "#f472b6", "#a3e635", "#fbbf24")


def risk_colour(category: str) -> str:
    """Colour for a risk category, with a neutral fallback."""
    return RISK_COLOURS.get(category, TEXT_MUTED)


# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
CSS = f"""
<style>
  .stApp {{
      background:
          radial-gradient(1200px 600px at 15% -10%, #10203a 0%, transparent 60%),
          radial-gradient(900px 500px at 90% 0%, #0d2b32 0%, transparent 55%),
          {BACKGROUND};
  }}

  /* Sidebar */
  [data-testid="stSidebar"] {{
      background: linear-gradient(180deg, #0a1424 0%, #08111f 100%);
      border-right: 1px solid {BORDER};
  }}
  [data-testid="stSidebar"] h1,
  [data-testid="stSidebar"] h2,
  [data-testid="stSidebar"] h3 {{ color: {TEXT}; }}
  [data-testid="stSidebar"] [role="radiogroup"] label {{
      padding: 0.35rem 0.5rem;
      border-radius: 8px;
      transition: background 120ms ease;
  }}
  [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
      background: {SURFACE_RAISED};
  }}

  /* Typography */
  h1, h2, h3, h4 {{ letter-spacing: -0.01em; color: {TEXT}; }}
  .ts-hero-title {{
      font-size: 1.85rem;
      font-weight: 700;
      margin: 0 0 0.15rem 0;
      color: {TEXT};
  }}
  .ts-hero-sub {{
      font-size: 0.95rem;
      color: {TEXT_MUTED};
      margin: 0 0 1.1rem 0;
      max-width: 70ch;
  }}
  .ts-section {{
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.09em;
      text-transform: uppercase;
      color: {TEXT_FAINT};
      margin: 1.6rem 0 0.6rem 0;
  }}

  /* KPI cards */
  .ts-kpi {{
      background: linear-gradient(160deg, {SURFACE_RAISED} 0%, {SURFACE} 100%);
      border: 1px solid {BORDER};
      border-left: 3px solid var(--ts-accent, {BLUE});
      border-radius: 12px;
      padding: 0.85rem 0.95rem 0.9rem 0.95rem;
      height: 100%;
  }}
  .ts-kpi-label {{
      font-size: 0.72rem;
      letter-spacing: 0.07em;
      text-transform: uppercase;
      color: {TEXT_MUTED};
      font-weight: 600;
  }}
  .ts-kpi-value {{
      font-size: 1.62rem;
      font-weight: 700;
      color: {TEXT};
      line-height: 1.25;
      margin-top: 0.15rem;
  }}
  .ts-kpi-note {{
      font-size: 0.72rem;
      color: {TEXT_FAINT};
      margin-top: 0.15rem;
  }}

  /* Panels */
  .ts-panel {{
      background: {SURFACE};
      border: 1px solid {BORDER};
      border-radius: 12px;
      padding: 1rem 1.1rem;
  }}
  .ts-panel h4 {{ margin: 0 0 0.35rem 0; font-size: 0.95rem; }}

  /* Badges */
  .ts-badge {{
      display: inline-block;
      padding: 0.14rem 0.55rem;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
  }}

  /* Streamlit metric tweak so it matches the cards */
  [data-testid="stMetric"] {{
      background: {SURFACE};
      border: 1px solid {BORDER};
      border-radius: 12px;
      padding: 0.75rem 0.9rem;
  }}
  [data-testid="stMetricValue"] {{ font-size: 1.5rem; }}

  /* Tables and charts sit on the same surface */
  [data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; }}
  [data-testid="stPlotlyChart"] {{
      background: {SURFACE};
      border: 1px solid {BORDER};
      border-radius: 12px;
      padding: 0.35rem 0.35rem 0 0.35rem;
  }}

  /* Buttons */
  .stButton > button {{
      border-radius: 8px;
      border: 1px solid {BORDER};
      background: {SURFACE_RAISED};
      color: {TEXT};
      font-weight: 600;
  }}
  .stButton > button:hover {{
      border-color: {TEAL};
      color: {TEAL};
  }}
  .stDownloadButton > button {{
      border-radius: 8px;
      border: 1px solid {TEAL};
      background: transparent;
      color: {TEAL};
      font-weight: 600;
  }}

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {{ gap: 0.35rem; }}
  .stTabs [data-baseweb="tab"] {{
      background: {SURFACE};
      border: 1px solid {BORDER};
      border-radius: 8px 8px 0 0;
      padding: 0.4rem 0.9rem;
  }}

  footer, #MainMenu {{ visibility: hidden; }}
</style>
"""


def inject_css() -> None:
    """Apply the global stylesheet. Called once per script run."""
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Reusable UI fragments
# ---------------------------------------------------------------------------
def page_header(title: str, subtitle: str) -> None:
    """Page title block used at the top of every section."""
    st.markdown(
        f'<div class="ts-hero-title">{title}</div>'
        f'<div class="ts-hero-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    """Small uppercase section label."""
    st.markdown(f'<div class="ts-section">{title}</div>', unsafe_allow_html=True)


def kpi(column, label: str, value: str, note: str = "", accent: str = BLUE) -> None:
    """Render one KPI card inside a Streamlit column."""
    note_html = f'<div class="ts-kpi-note">{note}</div>' if note else ""
    column.markdown(
        f'<div class="ts-kpi" style="--ts-accent: {accent};">'
        f'<div class="ts-kpi-label">{label}</div>'
        f'<div class="ts-kpi-value">{value}</div>'
        f"{note_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def badge(category: str) -> str:
    """Inline HTML severity badge for a risk category."""
    colour = risk_colour(category)
    return (
        f'<span class="ts-badge" style="background: {colour}22; color: {colour}; '
        f'border: 1px solid {colour}55;">{category}</span>'
    )


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------
BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT_MUTED, family="Inter, Segoe UI, sans-serif", size=12),
    title_font=dict(color=TEXT, size=14),
    margin=dict(l=10, r=10, t=40, b=10),
    colorway=list(CHART_SEQUENCE),
    hoverlabel=dict(
        bgcolor=SURFACE_RAISED,
        bordercolor=BORDER,
        font=dict(color=TEXT, size=12),
    ),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        x=0,
        bgcolor="rgba(0,0,0,0)",
    ),
    xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
    yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
)


def styled(figure: go.Figure, height: int = 320, **overrides) -> go.Figure:
    """Apply the shared layout to a figure and return it."""
    layout = dict(BASE_LAYOUT)
    layout["height"] = height
    for key, value in overrides.items():
        if key in {"xaxis", "yaxis"} and isinstance(value, dict):
            merged = dict(layout[key])
            merged.update(value)
            layout[key] = merged
        else:
            layout[key] = value
    figure.update_layout(**layout)
    return figure
