"""Reports & Downloads, Settings & Aspects (admin), About & Help."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from . import ui_common as ui
from .config import DEFAULT_PROFILES, keywords_to_str, parse_keywords, reset_profiles, save_profiles
from .pipeline import Settings
from .reports import build_summary, chart_images, make_docx, make_pdf, to_csv, to_excel
from .sentiment import HF_SENTIMENT_MODELS, hf_status

S = ui.S


# ------------------------------------------------------------------ Reports
def export_panel(res, f, prefix="rep", title="CampusVoice AI - Feedback Analysis Report"):
    """PDF / Word / Excel / CSV export buttons for the CURRENT filters. Used on the dashboard and the Reports page."""
    ss = st.session_state
    c, a = f["comments"], f["aspects"]
    s = build_summary(c, a, f["desc"], title, ss.profile_name)
    files = ss.report_files
    stamp = time.strftime("%Y%m%d_%H%M")
    mk = {"pdf": lambda: make_pdf(s, chart_images(s, c, a)), "docx": lambda: make_docx(s, chart_images(s, c, a)),
          "xlsx": lambda: to_excel(s, c, a)}
    label = {"pdf": "Generate PDF report", "docx": "Generate Word report", "xlsx": "Generate Excel workbook"}
    cols = st.columns(3)
    for col, kind in zip(cols, ("pdf", "docx", "xlsx")):
        if col.button(label[kind], key=f"{prefix}_gen_{kind}"):
            with st.spinner("Building..."):
                files[kind] = {"desc": f["desc"], "bytes": mk[kind]()}
    meta = {"pdf": ("Download PDF", f"campusvoice_report_{stamp}.pdf", "application/pdf"),
            "docx": ("Download Word", f"campusvoice_report_{stamp}.docx",
                     "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            "xlsx": ("Download Excel", f"campusvoice_data_{stamp}.xlsx",
                     "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    d = st.columns(5)
    for col, kind in zip(d, ("pdf", "docx", "xlsx")):
        item = files.get(kind)
        if item and item["desc"] == f["desc"]:
            col.download_button(meta[kind][0], item["bytes"], meta[kind][1], meta[kind][2], key=f"{prefix}_dl_{kind}")
        elif item:
            col.caption(f"{kind.upper()} is out of date (filters changed) - generate again.")
    d[3].download_button("Comments (CSV)", to_csv(c), f"campusvoice_comments_{stamp}.csv", "text/csv", key=f"{prefix}_dl_csv")
    d[4].download_button("Aspect results (CSV)", to_csv(a), f"campusvoice_aspects_{stamp}.csv", "text/csv", key=f"{prefix}_dl_acsv")
    return s


def page_reports():
    res, f = ui.begin_page("Reports & Downloads", "Export the filtered analysis as PDF, Word, Excel or CSV. "
                           "The filters and date range used are printed in every report.")
    if res is None:
        return
    title = st.text_input("Report title", "CampusVoice AI - Feedback Analysis Report", key="r_title")
    ui.section("Export")
    s = export_panel(res, f, "rep", title)
    st.caption("Generated files follow the filters above; change a filter and generate again.")
    ui.section("Report preview")
    st.write(s["conclusion"])
    for r in s["recommendations"]:
        st.write("- " + r)
    st.dataframe(s["aspect_table"], hide_index=True, **S)


# ------------------------------------------------------------------ Settings
def page_settings():
    ss = st.session_state
    st.title("Settings & Aspect Configuration")
    t1, t2 = st.tabs(["Models & languages", "Aspects & profiles"])
    cur = ss.settings
    with t1:
        ok, msg = hf_status()
        st.caption(f"Transformers: {msg}")
        eng = st.radio("Sentiment engine", ["VADER (fast baseline, English)", "Pretrained transformer (Hugging Face)"],
                       index=int(cur.sentiment_engine == "transformer"), key="set_sent")
        models = list(HF_SENTIMENT_MODELS)
        model = st.selectbox("Transformer model", models, index=models.index(cur.hf_sentiment_model) if cur.hf_sentiment_model in models else 0,
                             key="set_model")
        st.caption("Models download on first use (internet needed) and are cached afterwards. They are pretrained by third parties - "
                   "not trained on your data. If loading fails the app falls back to VADER.")
        emo = st.radio("Emotion engine", ["Word-list fallback (offline)", "Pretrained transformer (English; Joy/Sadness/Anger/Fear/Surprise/Disgust/Neutral)"],
                       index=int(cur.emotion_engine == "transformer"), key="set_emo")
        tr = st.checkbox("Translate Hindi / Marathi / Hinglish comments to English (needs `deep-translator` and internet)", value=cur.translate, key="set_tr")
        ss.settings = Settings("transformer" if eng.startswith("Pretrained") else "vader", model,
                               "transformer" if emo.startswith("Pretrained") else "lexicon", tr, ss.profile_name)
        st.info("After changing settings, press **Re-run analysis** (a banner appears on analysis pages).")
        if ss.prepared is not None and st.button("Re-run analysis now", key="set_rerun"):
            ui.run_analysis_ui()
            st.success("Done.")
    with t2:
        name = ss.profile_name
        prof = ss.profiles[name]
        st.write(f"Editing profile: **{name}** (choose another in the sidebar).")
        st.caption("One row per aspect; keywords are comma-separated and can be English, Hindi, Marathi or romanised. "
                   "Add, edit or delete rows freely. Defaults in code are never overwritten.")
        df = pd.DataFrame({"Aspect": list(prof), "Keywords (comma-separated)": [keywords_to_str(k) for k in prof.values()]})
        edited = st.data_editor(df, num_rows="dynamic", key=f"ed_{name}", **S)
        new, errors = {}, []
        for _, r in edited.iterrows():
            a = str(r["Aspect"] or "").strip()
            kws = parse_keywords(r["Keywords (comma-separated)"])
            if not a and not kws:
                continue
            if not a or not kws:
                errors.append("Every aspect needs a name and at least one keyword.")
            elif a in new:
                errors.append(f"Duplicate aspect name: {a}")
            else:
                new[a] = kws
        for e in dict.fromkeys(errors):
            st.error(e)
        b1, b2, b3 = st.columns(3)
        if b1.button("Apply to this session", disabled=bool(errors) or not new, key="ap_apply"):
            ss.profiles[name] = new
            st.rerun()
        if b2.button("Save to disk (aspects_config.json)", disabled=bool(errors) or not new, key="ap_save"):
            ss.profiles[name] = new
            save_profiles(ss.profiles)
            st.success("Saved. Defaults in the code are untouched; delete aspects_config.json to restore them.")
        if b3.button("Reset this profile to default", disabled=name not in DEFAULT_PROFILES, key="ap_reset"):
            ss.profiles[name] = {a: list(k) for a, k in DEFAULT_PROFILES[name].items()}
            save_profiles(ss.profiles)
            st.rerun()
        st.divider()
        n1, n2 = st.columns([3, 1])
        newname = n1.text_input("New profile name (starts as a copy of the current one)", key="np_name")
        if n2.button("Create", key="np_go") and newname.strip():
            if newname.strip() in ss.profiles:
                st.error("A profile with that name already exists.")
            else:
                ss.profiles[newname.strip()] = {a: list(k) for a, k in prof.items()}
                save_profiles(ss.profiles)
                ss.profile_name = newname.strip()
                st.rerun()
        if name not in DEFAULT_PROFILES and st.button(f"Delete custom profile '{name}'", key="np_del"):
            del ss.profiles[name]
            save_profiles(ss.profiles)
            ss.profile_name = next(iter(DEFAULT_PROFILES))
            st.rerun()
        if st.button("Reset ALL profiles to defaults (deletes aspects_config.json)", key="np_all"):
            reset_profiles()
            from .config import load_profiles
            ss.profiles = load_profiles()
            ss.profile_name = next(iter(DEFAULT_PROFILES))
            st.rerun()


# ------------------------------------------------------------------ About
def page_about():
    st.title("About & Help")
    st.markdown("""
**CampusVoice AI v2** analyses feedback (colleges, courses, hostels, events, customer reviews) in English, Hindi and Marathi.

### Quick start
1. **Upload & Data** - upload CSV/Excel (or load the sample), choose the feedback/date/language columns, click *Analyse feedback*.
2. **Dashboard** - KPIs, trends, aspect sentiment, complaints and praise. Use the sidebar **Filters**; every chart and report follows them.
3. **Reports & Downloads** - PDF, Word, Excel and CSV exports for the filtered data.
4. **Settings & Aspects** - choose engines, translation, and edit aspects/keywords per profile (Hostel, Sports, Teaching, ...).

### How the KPI cards are calculated
- **Total feedback**: responses with non-empty text in the current selection.
- **Positive / Negative %**: share of *classified* responses (Positive, Neutral, Negative or Mixed). Missing or "Unclear" sentiment is excluded from percentages.
- **Overall satisfaction (0-100)** = 100 x (Positive + 0.5 x Neutral + 0.5 x Mixed) / classified responses. 100 = everyone positive, 50 = all neutral/mixed or an even positive/negative split, 0 = everyone negative.
- All cards update with the filters and with each new analysis.

### Which parts need internet or a download?
| Feature | Needs |
|---|---|
| VADER, word-list emotion, aspects, topics, reports | nothing extra (offline) |
| Hugging Face sentiment / emotion models | `pip install transformers torch`; models download on first use (hundreds of MB to ~1 GB) |
| Translation of Hindi/Marathi | `pip install deep-translator` and internet |
| Real Word2Vec | `pip install gensim` (Python 3.12 recommended); otherwise a labelled PPMI+SVD fallback |
| Web Scraping Lab | internet and the target site's permission |

### Honest limitations
- VADER is English-only. Hindi/Marathi/Hinglish rely on a multilingual model, translation, or a small low-reliability word-list.
- Marathi support in public models is limited; check results manually.
- Aspect detection is keyword based. It cannot find aspects you did not list, and misses sarcasm.
- Pretrained models are **not** trained on your data; agreement between two models is not accuracy. For a trustworthy accuracy figure, hand-label a sample and compare.
- Small datasets (under ~30 comments) give unstable percentages and topics.
- Machine translations can change meaning and are always shown separately from the original text.
- Results support, not replace, human decisions. Keep the data anonymous.
""")
