"""Streamlit helpers shared by all pages: theme, KPI cards, in-page filters, page scaffolding, session state."""
from __future__ import annotations

import dataclasses
import html
import re

import pandas as pd
import streamlit as st

from . import theme
from .charts import ORDER
from .config import DEFAULT_PROFILE, load_profiles
from .kpis import SAT_FORMULA, compute_kpis, fmt_int, fmt_pct, satisfaction_label
from .pipeline import Settings, profile_signature, run_analysis


def _stretch() -> dict:
    m = re.findall(r"\d+", st.__version__)
    ver = (int(m[0]), int(m[1])) if len(m) > 1 else (0, 0)
    return {"width": "stretch"} if ver >= (1, 50) else {"use_container_width": True}


S = _stretch()  # use as st.dataframe(df, **S) / st.plotly_chart(fig, **S)
PAGE_OBJS: dict = {}  # name -> st.Page, filled by app.py on every run


def inject_css():
    st.markdown(theme.CSS, unsafe_allow_html=True)


def init_state():
    ss = st.session_state
    ss.setdefault("profiles", load_profiles())
    ss.setdefault("profile_name", DEFAULT_PROFILE)
    ss.setdefault("settings", Settings())
    for k in ("raw", "prepared", "results", "filtered", "prep_report"):
        ss.setdefault(k, None)
    ss.setdefault("report_files", {})
    ss.setdefault("fs", {})  # remembered filter values (survive visiting pages without a filter bar)


def link_to(name: str, label: str | None = None, icon: str | None = None):
    page = PAGE_OBJS.get(name)
    if page is not None:
        st.page_link(page, label=label or name, icon=icon)


def profile_aspects() -> dict:
    ss = st.session_state
    return ss.profiles[ss.profile_name]


def current_settings() -> Settings:
    ss = st.session_state
    return dataclasses.replace(ss.settings, profile=ss.profile_name)


def run_analysis_ui() -> bool:
    ss = st.session_state
    if ss.prepared is None:
        st.error("Upload and prepare a dataset first.")
        return False
    with st.status("Analysing feedback...", expanded=True) as status:
        ss.settings = current_settings()
        ss.results = run_analysis(ss.prepared, ss.settings, profile_aspects(), progress=st.write)
        ss.report_files = {}
        ss.fs = {}
        status.update(label="Analysis complete", state="complete", expanded=False)
    return True


def empty_state(title="No analysed feedback yet", msg="Upload a CSV/Excel file (or load the sample dataset) and run the analysis."):
    st.info(f"**{title}**\n\n{msg}")
    link_to("Upload & Data", "Go to Upload & Data", ":material/upload_file:")


def is_stale(res) -> bool:
    return res["settings_key"] != current_settings().key() or res["profile_sig"] != profile_signature(profile_aspects())


def stale_banner():
    res = st.session_state.results
    if res is not None and is_stale(res):
        c1, c2 = st.columns([4, 1])
        c1.warning("Settings, profile or aspect keywords changed since the last analysis. Results below are from the old settings.")
        if c2.button("Re-run analysis", key="rerun_banner"):
            run_analysis_ui()
            st.rerun()


def show_notes(res):
    if res["notes"]:
        with st.expander(f"Model and language notes ({len(res['notes'])})"):
            for n in res["notes"]:
                st.write("- " + n)


# ------------------------------------------------------------------ layout pieces
def brand():
    st.markdown('<div class="cv-brand"><div class="cv-logo">\U0001F393</div><div><div class="cv-brand-name">CampusVoice AI</div>'
                '<div class="cv-brand-tag">Student feedback intelligence</div></div></div>', unsafe_allow_html=True)


def nav_label(text: str):
    st.markdown(f'<div class="cv-nav-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="cv-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="cv-section">{html.escape(title)}</div>', unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", icon: str = "", accent: str = theme.BLUE, pct: str = "", tip: str = ""):
    e = html.escape
    st.markdown(
        f'<div class="cv-kpi" style="--accent:{accent}" title="{e(tip)}"><div class="cv-kpi-top">'
        f'<span class="cv-kpi-label">{e(label)}</span><span class="cv-kpi-icon">{icon}</span></div>'
        f'<div class="cv-kpi-value">{e(value)}<span class="cv-kpi-pct">{e(pct)}</span></div>'
        f'<div class="cv-kpi-sub">{e(sub)}</div></div>', unsafe_allow_html=True)


def render_kpis(df):
    """Four KPI cards computed from the (filtered) data. Safe for empty data / missing columns."""
    k = compute_kpis(df)
    c = st.columns(4)
    with c[0]:
        extra = f" | {fmt_int(k['unclassified'])} unclassified" if k["unclassified"] else ""
        kpi_card("Total feedback", fmt_int(k["total"]), f"valid responses{extra}", "\U0001F4AC", theme.BLUE,
                 tip="Responses with non-empty feedback text in the current selection")
    with c[1]:
        kpi_card("Positive feedback", fmt_int(k["positive"]), f"of {fmt_int(k['classified'])} classified responses", "\U0001F44D",
                 theme.GREEN, pct=fmt_pct(k["pct_positive"]) if k["classified"] else "", tip="Positive / classified responses")
    with c[2]:
        kpi_card("Negative feedback", fmt_int(k["negative"]), f"of {fmt_int(k['classified'])} classified responses", "\u26A0\uFE0F",
                 theme.CORAL, pct=fmt_pct(k["pct_negative"]) if k["classified"] else "", tip="Negative / classified responses")
    with c[3]:
        sat = k["satisfaction"]
        kpi_card("Overall satisfaction", "-" if sat is None else f"{sat:.1f}", "Positive = 1, Neutral/Mixed = 1/2, Negative = 0 (0-100)",
                 "\u2B50", theme.TEAL, pct="" if sat is None else satisfaction_label(sat), tip=SAT_FORMULA)
    if k["total"] and not k["classified"]:
        st.caption("None of the selected responses has a usable sentiment label, so sentiment KPIs are unavailable.")


# ------------------------------------------------------------------ filters
def apply_filter_state(res: dict, fs: dict) -> dict:
    """Pure function: apply remembered filter values to the analysis results."""
    c, agg = res["comments"], res["aspects"]
    mask, desc = pd.Series(True, index=c.index), []
    if fs.get("sent"):
        mask &= c.sentiment.isin(fs["sent"]); desc.append("Sentiment: " + ", ".join(fs["sent"]))
    if fs.get("asp"):
        ids = set(agg[agg.aspect.isin(fs["asp"])].comment_idx)
        mask &= c.comment_idx.isin(ids); desc.append("Aspect: " + ", ".join(fs["asp"]))
    if fs.get("emo"):
        mask &= c.emotion.isin(fs["emo"]); desc.append("Emotion: " + ", ".join(fs["emo"]))
    if fs.get("lang"):
        mask &= c.language.isin(fs["lang"]); desc.append("Language: " + ", ".join(fs["lang"]))
    kw = (fs.get("kw") or "").strip()
    if kw:
        mask &= (c.feedback.str.contains(kw, case=False, regex=False) |
                 c.english_translation.str.contains(kw, case=False, regex=False) |
                 c.keywords.fillna("").str.contains(kw, case=False, regex=False))
        desc.append(f"Search: '{kw}'")
    rng = fs.get("date")
    if rng and c.date.notna().any():
        dmin, dmax = c.date.min().date(), c.date.max().date()
        if (rng[0], rng[1]) != (dmin, dmax):
            lo, hi = pd.Timestamp(rng[0]), pd.Timestamp(rng[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            mask &= c.date.between(lo, hi); desc.append(f"Date: {rng[0]} to {rng[1]}")
    cdf = c[mask]
    adf = agg[agg.comment_idx.isin(cdf.comment_idx)]
    if fs.get("asp"):
        adf = adf[adf.aspect.isin(fs["asp"])]
    segs, rows = res["segments"], res["aspect_rows"]
    return {"comments": cdf, "aspects": adf, "rows": rows[rows.comment_idx.isin(cdf.comment_idx)],
            "segments": segs[segs.comment_idx.isin(cdf.comment_idx)] if len(segs) else segs,
            "desc": "; ".join(desc) if desc else f"No filters (all {len(c)} comments)", "active": bool(desc)}


def current_filtered():
    """Filtered data from remembered filter values, without drawing any widget."""
    res = st.session_state.results
    if res is None:
        return None
    return apply_filter_state(res, st.session_state.fs)


def filter_bar(res: dict, expanded: bool = True) -> dict:
    """Draw the in-page filter controls (date range + sentiment/aspect/emotion/language/search)."""
    ss = st.session_state
    fs = ss.fs
    c, agg, rid = res["comments"], res["aspects"], res["run_id"]
    if fs.get("run_id") != rid:
        fs.clear(); fs["run_id"] = rid

    def pick(label, options, name):
        default = [v for v in fs.get(name, []) if v in options]
        fs[name] = st.multiselect(label, options, default=default, key=f"f_{name}_{rid}")

    with st.expander("Filters", expanded=expanded):
        r1 = st.columns(3)
        has_dates = c.date.notna().any()
        with r1[0]:
            if has_dates:
                dmin, dmax = c.date.min().date(), c.date.max().date()
                saved = fs.get("date") or (dmin, dmax)
                rng = st.date_input("Date range", value=saved, min_value=dmin, max_value=dmax, key=f"f_date_{rid}")
                if isinstance(rng, (tuple, list)) and len(rng) == 2:
                    fs["date"] = (rng[0], rng[1])
            else:
                st.caption("No date column in this dataset - date filter unavailable.")
        with r1[1]:
            pick("Sentiment", [s for s in ORDER if s in set(c.sentiment)], "sent")
        with r1[2]:
            pick("Aspect / topic", sorted(agg["aspect"].unique()) if len(agg) else [], "asp")
        r2 = st.columns(3)
        with r2[0]:
            pick("Emotion", sorted(c.emotion.unique()), "emo")
        with r2[1]:
            pick("Language", sorted(c.language.unique()), "lang")
        with r2[2]:
            fs["kw"] = st.text_input("Search keywords", value=fs.get("kw", ""), key=f"f_kw_{rid}", placeholder="e.g. wifi, hostel")
    f = apply_filter_state(res, fs)
    ss.filtered = f
    if f["active"]:
        chips = "".join(f'<span class="cv-chip">{html.escape(p)}</span>' for p in f["desc"].split("; "))
        st.markdown(chips, unsafe_allow_html=True)
    return f


def begin_page(title: str, subtitle: str = "", kpis: bool = False, filters: bool = True, filters_expanded: bool = False):
    """Standard page scaffold. Returns (results, filtered) or (None, None) when there is nothing to show.

    On the dashboard the KPI cards sit directly under the title and the filters directly under the cards;
    the cards are filled in after the filters are read, so they always reflect the active filters."""
    page_header(title, subtitle)
    res = st.session_state.results
    if res is None:
        empty_state()
        return None, None
    stale_banner()
    kpi_slot = st.container() if kpis else None
    f = filter_bar(res, filters_expanded) if filters else apply_filter_state(res, st.session_state.fs)
    if filters is False:
        st.session_state.filtered = f
    if kpi_slot is not None:
        with kpi_slot:
            render_kpis(f["comments"])
    if f["comments"].empty:
        st.warning("No comments match the current filters. Clear or widen the filters above.")
        return None, None
    st.caption(f"Showing {len(f['comments']):,} of {len(res['comments']):,} comments | {f['desc']}")
    return res, f


def get_filtered():
    return st.session_state.get("filtered")
