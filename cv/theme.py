"""Design tokens (navy / white / light-grey with teal accents) shared by the CSS, the charts and the KPI cards."""
NAVY = "#0B2545"
BLUE = "#1D4E89"
TEAL = "#13A89E"
BG = "#F5F7FB"
CARD = "#FFFFFF"
BORDER = "#E3E9F2"
TEXT = "#1F2A44"
MUTED = "#6B7A99"
GREEN = "#2E9E6B"
CORAL = "#E0534A"
AMBER = "#F2A93B"
GREY = "#94A3B8"
LIGHT_GREY = "#CBD5E1"

SENTIMENT_COLORS = {"Positive": GREEN, "Negative": CORAL, "Neutral": GREY, "Mixed": AMBER, "Unclear": LIGHT_GREY}
SEQUENCE = [BLUE, TEAL, AMBER, CORAL, GREEN, GREY, NAVY]
FONT = "-apple-system, 'Segoe UI', Inter, Roboto, 'Helvetica Neue', Arial, sans-serif"

CSS = f"""
<style>
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}
html, body, [class*="css"] {{ font-family: {FONT}; }}
h1 {{ font-size: 1.75rem !important; font-weight: 700 !important; color: {NAVY}; letter-spacing: -.01em; margin-bottom: .1rem; }}
h2 {{ font-size: 1.25rem !important; font-weight: 650 !important; color: {NAVY}; }}
h3 {{ font-size: 1.05rem !important; font-weight: 650 !important; color: {NAVY}; }}
.cv-sub {{ color: {MUTED}; font-size: .95rem; margin: 0 0 1.1rem 0; }}
.cv-section {{ margin: 1.6rem 0 .5rem 0; padding-bottom: .35rem; border-bottom: 1px solid {BORDER};
  font-size: 1.1rem; font-weight: 650; color: {NAVY}; }}
.cv-brand {{ display:flex; align-items:center; gap:.6rem; padding:.2rem 0 .8rem 0; }}
.cv-logo {{ width:38px; height:38px; border-radius:11px; background:linear-gradient(135deg,{NAVY},{TEAL});
  color:#fff; display:flex; align-items:center; justify-content:center; font-size:20px; box-shadow:0 2px 6px rgba(11,37,69,.25); }}
.cv-brand-name {{ font-weight:750; font-size:1.12rem; color:{NAVY}; line-height:1.1; }}
.cv-brand-tag {{ font-size:.74rem; color:{MUTED}; }}
.cv-nav-label {{ font-size:.7rem; letter-spacing:.09em; text-transform:uppercase; color:{MUTED}; margin:.9rem 0 .15rem .2rem; font-weight:650; }}
.cv-kpi {{ background:{CARD}; border:1px solid {BORDER}; border-left:4px solid var(--accent); border-radius:14px;
  padding:15px 18px 13px 18px; box-shadow:0 1px 3px rgba(11,37,69,.07); height:100%; }}
.cv-kpi-top {{ display:flex; justify-content:space-between; align-items:center; }}
.cv-kpi-label {{ font-size:.78rem; font-weight:650; letter-spacing:.04em; text-transform:uppercase; color:{MUTED}; }}
.cv-kpi-icon {{ width:28px; height:28px; border-radius:8px; display:flex; align-items:center; justify-content:center;
  background:color-mix(in srgb, var(--accent) 14%, white); font-size:15px; }}
.cv-kpi-value {{ font-size:1.9rem; font-weight:750; color:{NAVY}; line-height:1.25; margin-top:.2rem; }}
.cv-kpi-pct {{ font-size:1rem; font-weight:650; color:var(--accent); margin-left:.35rem; }}
.cv-kpi-sub {{ font-size:.78rem; color:{MUTED}; margin-top:.1rem; }}
[data-testid="stMetric"] {{ background:{CARD}; border:1px solid {BORDER}; border-radius:12px; padding:12px 16px;
  box-shadow:0 1px 3px rgba(11,37,69,.06); }}
[data-testid="stMetricLabel"] {{ color:{MUTED}; }}
[data-testid="stMetricValue"] {{ color:{NAVY}; }}
[data-testid="stSidebar"] {{ border-right:1px solid {BORDER}; }}
[data-testid="stExpander"] {{ background:{CARD}; border:1px solid {BORDER}; border-radius:12px; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}
.cv-filters {{ background:{CARD}; border:1px solid {BORDER}; border-radius:12px; padding:.2rem .9rem .6rem .9rem; margin:.4rem 0 .6rem 0; }}
.cv-chip {{ display:inline-block; background:#E8F6F5; color:#0B6E67; border-radius:999px; padding:2px 10px; font-size:.78rem; margin-right:6px; }}
.cv-insight {{ background:{CARD}; border:1px solid {BORDER}; border-left:4px solid {TEAL}; border-radius:10px;
  padding:.65rem .9rem; margin:.4rem 0; font-size:.94rem; color:{TEXT}; }}
</style>
"""


def plotly_layout(height: int = 340) -> dict:
    return dict(
        height=height, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=TEXT),
        title=dict(font=dict(size=15, color=NAVY)), colorway=SEQUENCE,
        legend=dict(orientation="h", y=-0.18, font=dict(size=12)),
        xaxis=dict(gridcolor="#EEF2F8", zeroline=False), yaxis=dict(gridcolor="#EEF2F8", zeroline=False),
    )
