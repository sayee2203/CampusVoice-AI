"""Main analysis pages: Dashboard, Upload, Sentiment, ABSA, Emotion, Topics, Multilingual, Explorer."""
from __future__ import annotations

import dataclasses
import html
from pathlib import Path

import pandas as pd
import streamlit as st

from . import charts, insights, ui_common as ui
from .aspects import aspect_summary_table, analyze_aspects, aggregate_by_comment, compile_profile
from .data import DataError, excel_sheets, load_path, prepare, read_upload, save_copy, suggest_mapping
from .emotion import analyze_emotions
from .languages import NON_ENGLISH, detect_language
from .pages_admin import export_panel
from .pipeline import add_transformer_comparison
from .sentiment import HF_SENTIMENT_MODELS, analyze_texts, hf_status
from .topics import (complaints_and_praise, corpus_top_terms, keybert_keywords, lda_topics, ngram_counts,
                     word_freq, wordcloud_figure)

S = ui.S
SAMPLE = Path(__file__).resolve().parent.parent / "sample_feedback_v2.csv"


def _begin(title, subtitle, embedded, **kw):
    """Standalone page -> full scaffold (header, filters). Embedded as a tab -> reuse the parent's results/filters."""
    if embedded:
        return st.session_state.results, st.session_state.filtered
    return ui.begin_page(title, subtitle, **kw)


# ------------------------------------------------------------------ Dashboard Overview
def page_dashboard():
    res, f = ui.begin_page("Dashboard Overview", "A snapshot of what students are saying: satisfaction, topics and trends in one place.",
                           kpis=True, filters=True, filters_expanded=True)
    if res is None:
        return
    c, a = f["comments"], f["aspects"]
    ui.show_notes(res)

    ui.section("Sentiment distribution")
    l, r = st.columns(2)
    l.plotly_chart(charts.sentiment_donut(c), key="d_donut", **S)
    r.plotly_chart(charts.emotion_bar(c), key="d_emo", **S)

    ui.section("Topic-wise feedback analysis")
    if a.empty:
        st.info("No aspects were detected in the selected comments. Add keywords in Settings & Aspects.")
    else:
        pct_mode = st.toggle("Show percentages", key="d_pct")
        st.plotly_chart(charts.aspect_stacked(a, pct_mode), key="d_asp", **S)
        l, r = st.columns(2)
        for col, lab, k in ((l, "Positive", "d_pos"), (r, "Negative", "d_neg")):
            fig = charts.aspect_top_bar(a, lab)
            if fig:
                col.plotly_chart(fig, key=k, **S)
            else:
                col.info(f"No {lab.lower()} aspect mentions.")
        comp, praise = complaints_and_praise(a)
        t1, t2 = st.tabs(["Common complaints", "Frequently praised"])
        t1.dataframe(comp, hide_index=True, **S) if len(comp) else t1.info("No negative aspect mentions.")
        t2.dataframe(praise, hide_index=True, **S) if len(praise) else t2.info("No positive aspect mentions.")

    ui.section("Feedback trends over time")
    if c.date.notna().any():
        x, y = st.columns(2)
        fq = x.selectbox("Group by", list(charts.FREQ), index=1, key="d_freq")
        md = y.radio("Show", ["Volume by sentiment", "Average score"], horizontal=True, key="d_mode")
        st.plotly_chart(charts.trend_chart(c, charts.FREQ[fq], "counts" if md.startswith("Volume") else "avg"), key="d_trend", **S)
        ui.link_to("Trends & Insights", "More: satisfaction trend, aspect heat-map and insights", ":material/trending_up:")
    else:
        st.info("This dataset has no date column, so no trend can be shown (dates are never invented). Add a column such as `Date` "
                "(YYYY-MM-DD, or a Google Forms Timestamp), re-upload the file and select it as the date column on Upload & Data.")

    ui.section("Recent feedback")
    recent = c.sort_values("date", ascending=False, na_position="last") if c.date.notna().any() else c.sort_values("comment_id", ascending=False)
    show = recent.head(15).assign(Topics=lambda d: d.aspect_tags.str.replace("|", ", ", regex=False).replace("", "-"))
    show = show[["date", "feedback", "sentiment", "Topics", "emotion"]].rename(columns={"date": "Date", "feedback": "Feedback",
                                                                                         "sentiment": "Sentiment", "emotion": "Emotion"})
    st.dataframe(show, hide_index=True, column_config={"Feedback": st.column_config.TextColumn(width="large")}, **S)
    st.caption("Showing the 15 most recent of the selected comments. Open Feedback Analysis to search and sort all of them.")

    ui.section("Reports and exports")
    export_panel(res, f, "dash")


# ------------------------------------------------------------------ Upload
def page_upload():
    ss = st.session_state
    st.title("Feedback Upload & Data Management")
    st.caption("Your original file is never modified. Analysis works on an in-memory copy; saving a copy creates a new timestamped file.")
    up = st.file_uploader("Upload a CSV or Excel (.xlsx) file", type=["csv", "xlsx"], key="uploader")
    if st.button("Load the sample dataset (synthetic, includes dates, Hindi and Marathi)", key="load_sample"):
        ss.raw, ss.raw_sig, ss.raw_name = load_path(SAMPLE), ("sample", 0), SAMPLE.name
        ss.prepared = ss.results = None
    if up is not None:
        data, sheet = up.getvalue(), None
        if up.name.lower().endswith(".xlsx"):
            sheets = excel_sheets(data)
            if len(sheets) > 1:
                sheet = st.selectbox("Excel sheet", sheets, key="sheet_pick")
        sig = (up.name, up.size, sheet)
        if ss.get("last_up") != sig:  # only react to a NEW upload, so 'Load sample' is not overridden
            try:
                ss.raw, ss.raw_sig, ss.raw_name, ss.last_up = read_upload(data, up.name, sheet=sheet), sig, up.name, sig
                ss.prepared = ss.results = None
            except DataError as e:
                st.error(str(e))
                return
    raw = ss.get("raw")
    if raw is None:
        ui.empty_state("No file loaded", "Upload a file above, or load the sample dataset to explore the app.")
        return
    st.subheader(f"Preview: {ss.raw_name}")
    st.caption(f"{len(raw)} rows x {raw.shape[1]} columns")
    st.dataframe(raw.head(10), **S)

    st.subheader("Column mapping")
    cols, sug, sig = list(raw.columns), suggest_mapping(raw), ss.raw_sig
    c1, c2, c3 = st.columns(3)
    text = c1.selectbox("Feedback text column (required)", cols, index=cols.index(sug["text"]) if sug["text"] in cols else 0, key=f"m_text_{sig}")
    opts = ["(none)"] + cols
    date = c2.selectbox("Date column (optional)", opts, index=opts.index(sug["date"]) if sug["date"] in opts else 0, key=f"m_date_{sig}")
    lang = c3.selectbox("Language column (optional)", opts, index=opts.index(sug["language"]) if sug["language"] in opts else 0, key=f"m_lang_{sig}")
    dedup = st.checkbox("Remove duplicate comments", value=False, key=f"m_dup_{sig}")
    mapping = {"text": text, "date": None if date == "(none)" else date, "language": None if lang == "(none)" else lang}
    try:
        prepared, rep = prepare(raw, mapping, dedup)
    except DataError as e:
        st.error(str(e))
        return
    st.subheader("Data quality")
    q = st.columns(5)
    q[0].metric("Usable comments", rep["rows_out"])
    q[1].metric("Empty removed", rep["empty_removed"])
    q[2].metric("Duplicates found", rep["duplicates_found"])
    q[3].metric("Very short (<4 chars)", rep["very_short"])
    q[4].metric("Missing dates", rep["missing_dates"] if rep["has_dates"] else "n/a")
    if rep["missing_by_column"]:
        st.caption("Missing values by column: " + ", ".join(f"{k}: {v}" for k, v in rep["missing_by_column"].items()))
    if mapping["date"] and not rep["has_dates"]:
        st.warning("The selected date column could not be parsed as dates, so date features will be disabled.")
    if rep["rows_out"] == 0:
        st.error("No usable comments after removing empty rows.")
        return
    st.dataframe(prepared.head(8), **S)
    b1, b2 = st.columns([1, 1])
    if b1.button("Analyse feedback", type="primary", key="run_btn"):
        ss.prepared, ss.prep_report = prepared, rep
        if ui.run_analysis_ui():
            st.success("Analysis complete.")
            ui.link_to("Dashboard Overview", "Open the Dashboard", ":material/dashboard:")
    if b2.button("Save a copy of the prepared data", key="save_copy"):
        p = save_copy(prepared)
        st.success(f"Saved a new file: {p}")


# ------------------------------------------------------------------ Sentiment
def page_sentiment(embedded=False):
    ss = st.session_state
    res, f = _begin("Sentiment Analysis", "How positive or negative feedback is, and how two models compare.", embedded)
    if res is None:
        return
    c = f["comments"]
    eng = res["settings"].sentiment_engine
    st.info(f"Current engine: **{'Pretrained transformer' if eng == 'transformer' else 'VADER (rule-based, English)'}**. "
            "Hindi/Marathi/Hinglish are NOT handled by VADER: they use a multilingual model, a translation, or a low-reliability word-list "
            "(see the engine column). Change the engine in Settings & Aspects.")
    ui.show_notes(res)
    l, r = st.columns([1, 1])
    l.plotly_chart(charts.sentiment_donut(c), key="s_donut", **S)
    sc = c.sentiment_score.dropna()
    if len(sc):
        import plotly.express as px
        fig = px.histogram(c.dropna(subset=["sentiment_score"]), x="sentiment_score", nbins=20, title="Score distribution")
        r.plotly_chart(charts._style(fig), key="s_hist", **S)
    show = c[["comment_id", "feedback", "language", "sentiment", "sentiment_score", "sentiment_confidence", "sentiment_engine"]]
    st.dataframe(show, hide_index=True, **S)

    st.subheader("Compare VADER with a pretrained classifier")
    ok, msg = hf_status()
    if not ok:
        st.info(msg + "  (The app works without it; VADER stays as the baseline.)")
    else:
        model = st.selectbox("Pretrained model", list(HF_SENTIMENT_MODELS), key="cmp_model")
        st.caption("The first run downloads the model (internet needed, large file). These models are pretrained by others and are "
                   "**not trained on your data**.")
        if st.button("Run transformer on the whole dataset", key="cmp_btn"):
            with st.spinner("Loading model and scoring..."):
                notes = add_transformer_comparison(res, dataclasses.replace(ss.settings, hf_sentiment_model=model))
            for n in notes:
                st.warning(n)
            st.rerun()
    full = res["comments"]
    both = full.dropna(subset=["sentiment_transformer"])
    both = both[both.sentiment_vader.notna()]
    if len(both):
        agree = (both.sentiment_vader == both.sentiment_transformer).mean() * 100
        st.metric("Agreement between VADER and transformer", f"{agree:.1f}%", help="Agreement is not accuracy: neither is ground truth.")
        ct = pd.crosstab(both.sentiment_vader, both.sentiment_transformer)
        st.plotly_chart(charts.confusion_heatmap(ct), key="cmp_heat", **S)
        dis = both[both.sentiment_vader != both.sentiment_transformer][["comment_id", "feedback", "sentiment_vader", "sentiment_transformer", "confidence_transformer"]]
        st.write(f"Disagreements ({len(dis)}):")
        st.dataframe(dis, hide_index=True, **S)

    st.subheader("Try your own comment")
    txt = st.text_area("Comment", "The teaching is excellent, but the hostel food is terrible.", key="s_try")
    use_hf = st.checkbox("Also run the transformer (loads the model)", disabled=not ok, key="s_try_hf")
    if st.button("Analyse text", key="s_try_btn") and txt.strip():
        code = detect_language(txt)
        v, notes = analyze_texts([txt], [code], None, "vader")
        st.write(f"Detected language: **{code}**")
        st.write(f"VADER / fallback: **{v[0].label}** (score {v[0].score if v[0].score is None else round(v[0].score, 3)}; {v[0].engine})")
        if use_hf:
            t, n2 = analyze_texts([txt], [code], None, "transformer", ss.settings.hf_sentiment_model)
            notes += n2
            conf = "" if t[0].confidence is None else f", confidence {t[0].confidence:.2f}"
            st.write(f"Transformer: **{t[0].label}**{conf} ({t[0].engine})")
        for n in notes:
            st.warning(n)


# ------------------------------------------------------------------ ABSA
def page_absa(embedded=False):
    ss = st.session_state
    res, f = _begin("Aspect-Based Sentiment Analysis", "", embedded)
    if res is None:
        return
    st.caption("Each aspect is scored separately inside a comment. Opposite opinions about the same aspect are reported as Mixed - never averaged.")
    with st.expander("How aspects are detected (and limitations)"):
        st.markdown(
            "1. Comments are split into clauses at *but / however / लेकिन / पण* and at *and / , / &* when each side names a different aspect.\n"
            "2. Aspects are found with the **editable keyword lists** in Settings & Aspects (longest match wins, so *hostel food* is not also counted as *food*).\n"
            "3. Every clause is scored on its own with the selected sentiment engine.\n\n"
            "**Limitations:** an aspect with no listed keyword is missed; sarcasm and references like *it/this* are not understood; "
            "keyword lists are not 'discovered by the model' - they are yours.")
    a = f["aspects"]
    ui.show_notes(res)
    if a.empty:
        st.info("No aspects detected in the selected comments.")
    else:
        tbl = aspect_summary_table(a)
        st.dataframe(tbl, hide_index=True, **S)
        st.plotly_chart(charts.aspect_stacked(a, st.toggle("Show percentages", key="a_pct")), key="a_stack", **S)
        pick = st.selectbox("See the evidence for an aspect", list(tbl.Aspect), key="a_pick")
        ev = a[a.aspect == pick].merge(f["comments"][["comment_idx", "comment_id", "feedback"]], on="comment_idx")
        st.dataframe(ev[["comment_id", "label", "evidence", "feedback"]], hide_index=True, **S)
    none = (f["comments"].aspect_tags == "").mean() * 100
    st.caption(f"{none:.0f}% of the selected comments mention no listed aspect. Add keywords in Settings & Aspects to improve coverage.")

    st.subheader("Try a sentence")
    txt = st.text_area("Feedback", "The teaching is excellent, but the hostel food is terrible.", key="a_try")
    if st.button("Analyse aspects", key="a_try_btn") and txt.strip():
        code = detect_language(txt)

        def scorer(texts, codes):
            r, n = analyze_texts(texts, codes, None, ss.settings.sentiment_engine, ss.settings.hf_sentiment_model)
            for m in n:
                st.warning(m)
            return r
        rows, _ = analyze_aspects([txt], compile_profile(ui.profile_aspects()), scorer, [code])
        if rows.empty:
            st.info("No aspect keywords were found in this text.")
        else:
            st.dataframe(aggregate_by_comment(rows)[["aspect", "label", "evidence"]], hide_index=True, **S)


# ------------------------------------------------------------------ Emotion
EXAMPLES = ["I am so happy with the workshop, it was amazing!", "The lab computers keep crashing, this is frustrating.",
            "I am worried about the number of companies visiting for placements.", "Wow, I did not expect such a great fest!",
            "The mess food is disgusting and nobody listens."]


def page_emotion(embedded=False):
    ss = st.session_state
    res, f = _begin("Emotion Detection", "", embedded)
    if res is None:
        return
    st.caption("Emotion is not the same as sentiment: a comment can be negative in sentiment and sad, angry or fearful in emotion.")
    c = f["comments"]
    eng = c.emotion_engine.mode().iloc[0] if len(c) else ""
    st.info(f"Emotion engine used: **{eng}**. Switch to the pretrained transformer in Settings & Aspects (English text or English translations).")
    ui.show_notes(res)
    l, r = st.columns(2)
    l.plotly_chart(charts.emotion_bar(c), key="e_bar", **S)
    idx = set(c.index)
    scores = [s for s, i in zip(res["emotion_scores"], res["comments"].index) if i in idx]
    fig = charts.emotion_mean_scores(scores)
    if fig is not None and c.emotion_confidence.notna().any():
        r.plotly_chart(fig, key="e_scores", **S)
    else:
        r.info("Confidence scores are available only with the transformer model.")
    st.dataframe(c[["comment_id", "feedback", "emotion", "emotion_confidence", "emotion_engine"]], hide_index=True, **S)
    st.subheader("Try it")
    ex = st.selectbox("Example", EXAMPLES, key="e_ex")
    txt = st.text_area("Or type your own", ex, key="e_try")
    if st.button("Detect emotion", key="e_btn") and txt.strip():
        code = detect_language(txt)
        out, notes = analyze_emotions([txt], [code], None, ss.settings.emotion_engine)
        e = out[0]
        st.write(f"**{e.label}**" + ("" if e.confidence is None else f" (confidence {e.confidence:.2f})") + f" - {e.engine}")
        if e.scores:
            st.bar_chart(pd.Series(e.scores).sort_values(ascending=False))
        for n in notes:
            st.warning(n)


# ------------------------------------------------------------------ Topics
def page_topics(embedded=False):
    res, f = _begin("Topic Analysis", "Keywords, phrases and topics discovered from the selected feedback.", embedded)
    if res is None:
        return
    st.caption("Everything here is computed from the selected feedback. Predefined aspect keywords are shown separately on the aspect pages.")
    c, a = f["comments"], f["aspects"]
    texts = c.feedback.tolist()
    t1, t2, t3, t4, t5 = st.tabs(["TF-IDF keywords", "Word frequency", "N-grams", "Topic modelling (LDA)", "Complaints & praise"])
    with t1:
        st.dataframe(corpus_top_terms(texts, 25), hide_index=True, **S)
        st.caption("Highest average TF-IDF weight across comments (unigrams and bigrams).")
        st.dataframe(c[["comment_id", "feedback", "keywords"]], hide_index=True, **S)
        if st.button("Try KeyBERT (optional, downloads a model)", key="kb"):
            df, msg = keybert_keywords(texts)
            st.dataframe(df, hide_index=True, **S) if df is not None else st.info(msg)
    with t2:
        wf = word_freq(texts, 30)
        if wf.empty:
            st.info("No words to count.")
        else:
            import plotly.express as px
            st.plotly_chart(charts._style(px.bar(wf.iloc[::-1], x="count", y="word", orientation="h", title="Most frequent words"), 600),
                            key="t_wf", **S)
            fig = wordcloud_figure(dict(zip(wf["word"], wf["count"])))
            if fig is not None:
                st.pyplot(fig)
            else:
                st.caption("Word cloud skipped (install `wordcloud` to enable; Devanagari words are shown in the bar chart).")
    with t3:
        n = st.radio("N-gram size", [1, 2, 3], index=1, horizontal=True, format_func=lambda k: {1: "Unigrams", 2: "Bigrams", 3: "Trigrams"}[k], key="t_n")
        st.dataframe(ngram_counts(texts, n, 25), hide_index=True, **S)
    with t4:
        k = st.slider("Number of topics", 2, 8, 4, key="t_k")
        out = lda_topics(texts, k)
        if "error" in out:
            st.info(out["error"])
        else:
            st.caption(out["note"])
            for t in out["topics"]:
                st.write(f"**{t['label']}**  \n{', '.join(t['words'])}")
            lab = {t["id"]: t["label"] for t in out["topics"]}
            tmp = pd.DataFrame({"topic": [lab.get(d, "n/a") for d in out["dominant"]], "sentiment": c.sentiment.values})
            ct = pd.crosstab(tmp.topic, tmp.sentiment)
            st.write("Topic-wise sentiment (comments per topic):")
            st.dataframe(ct, **S)
        if len(a):
            st.write("Aspect-wise feedback counts:")
            st.dataframe(a.groupby("aspect").size().rename("mentions").sort_values(ascending=False).reset_index(), hide_index=True, **S)
    with t5:
        comp, praise = complaints_and_praise(a)
        st.write("**Common complaints**")
        st.dataframe(comp, hide_index=True, **S) if len(comp) else st.info("No negative aspect mentions.")
        st.write("**Frequently praised areas**")
        st.dataframe(praise, hide_index=True, **S) if len(praise) else st.info("No positive aspect mentions.")


# ------------------------------------------------------------------ Multilingual
SUPPORT = {"hi": "Hindi: VADER is English-only. Use the multilingual transformer or translation for reliable results.",
           "mr": "Marathi: limited support. The multilingual model does not list Marathi as a fine-tuned language; verify results manually.",
           "mixed": "Mixed Devanagari/English: results may be unreliable; treat with care.",
           "romanized": "Romanised Hindi/Marathi (Hinglish): spelling varies a lot; accuracy is limited.",
           "other": "Other language: not specifically supported."}


def page_multilingual(embedded=False):
    res, f = _begin("Multilingual Analysis", "", embedded)
    if res is None:
        return
    c = f["comments"]
    ui.show_notes(res)
    l, r = st.columns(2)
    l.plotly_chart(charts.language_bar(c), key="m_bar", **S)
    r.plotly_chart(charts.language_sentiment(c), key="m_sent", **S)
    for code in sorted(set(c.language_code) & NON_ENGLISH):
        st.warning(SUPPORT[code])
    st.subheader("Original text vs machine translation")
    st.caption("Translations are machine generated, only shown when translation is enabled in Settings, and never replace the original text.")
    ne = c[c.language_code.isin(NON_ENGLISH)][["comment_id", "language", "feedback", "english_translation", "sentiment", "sentiment_engine"]]
    ne = ne.rename(columns={"feedback": "ORIGINAL text", "english_translation": "English translation (machine)"})
    if ne.empty:
        st.info("All selected comments were detected as English.")
    else:
        st.dataframe(ne, hide_index=True, **S)
    st.subheader("Language-wise summary")
    summ = c.groupby("language").agg(comments=("comment_id", "count"), avg_score=("sentiment_score", "mean")).round(2).reset_index()
    st.dataframe(summ, hide_index=True, **S)


# ------------------------------------------------------------------ Explorer
def page_explorer(embedded=False):
    res, f = _begin("Feedback Explorer", "", embedded)
    if res is None:
        return
    c = f["comments"]
    q = st.text_input("Search in comments (in addition to the sidebar filters)", key="x_q")
    if q.strip():
        c = c[c.feedback.str.contains(q.strip(), case=False, regex=False)]
    cols = ["comment_id", "date", "feedback", "english_translation", "language", "sentiment", "sentiment_score", "emotion",
            "aspects_summary", "keywords"] + [x for x in c.columns if x not in
                                              ("comment_idx", "language_code", "language_given", "sentiment_whole", "sentiment_vader", "sentiment_transformer",
                                               "confidence_transformer", "score_vader", "emotion_engine", "sentiment_engine", "sentiment_confidence",
                                               "emotion_confidence", "aspect_tags", "source_row", "feedback", "english_translation", "language", "sentiment",
                                               "sentiment_score", "emotion", "aspects_summary", "keywords", "date", "comment_id")]
    pick = st.multiselect("Columns", cols, default=cols[:8], key="x_cols")
    sort = st.selectbox("Sort by", pick or cols[:1], key="x_sort")
    asc = st.checkbox("Ascending", True, key="x_asc")
    view = c[pick or cols[:1]].sort_values(sort, ascending=asc, na_position="last")
    st.write(f"{len(view)} comments (click a column header to re-sort)")
    st.dataframe(view, hide_index=True, height=420, **S)
    st.download_button("Download this view (CSV)", view.to_csv(index=False).encode("utf-8-sig"), "feedback_view.csv", key="x_dl")
    if len(c):
        cid = st.selectbox("Inspect a comment", c.comment_id.tolist(), key="x_pick")
        row = c[c.comment_id == cid].iloc[0]
        st.markdown(f"**Original ({row.language}):** {row.feedback}")
        if row.english_translation:
            st.markdown(f"**English translation (machine):** {row.english_translation}")
        st.write(f"Sentiment: **{row.sentiment}** | Emotion: **{row.emotion}** | Keywords: {row.keywords}")
        ev = f["aspects"][f["aspects"].comment_idx == row.comment_idx]
        if len(ev):
            st.dataframe(ev[["aspect", "label", "evidence"]], hide_index=True, **S)
        else:
            st.caption("No listed aspect keywords were found in this comment.")


# ------------------------------------------------------------------ Composite pages (reuse the pages above as tabs)
def page_feedback_analysis():
    res, f = ui.begin_page("Feedback Analysis", "Search individual comments, see aspect-level opinions and the language mix.")
    if res is None:
        return
    t1, t2, t3 = st.tabs(["Feedback explorer", "Aspect-based sentiment", "Languages"])
    with t1:
        page_explorer(embedded=True)
    with t2:
        page_absa(embedded=True)
    with t3:
        page_multilingual(embedded=True)


def page_sentiment_hub():
    res, f = ui.begin_page("Sentiment Analysis", "How positive or negative feedback is, which emotions appear, and how two models compare.")
    if res is None:
        return
    t1, t2 = st.tabs(["Sentiment", "Emotions"])
    with t1:
        page_sentiment(embedded=True)
    with t2:
        page_emotion(embedded=True)


# ------------------------------------------------------------------ Trends & Insights
def page_trends():
    res, f = ui.begin_page("Trends & Insights", "How satisfaction changes over time, where problems cluster, and what the data says.")
    if res is None:
        return
    c, a = f["comments"], f["aspects"]
    ui.section("Key insights")
    for line in insights.generate_insights(c, a):
        st.markdown(f'<div class="cv-insight">{html.escape(line)}</div>', unsafe_allow_html=True)
    st.caption("Insights are generated by simple rules from the selected data (no invented figures). "
               "Satisfaction = 100 x (Positive + 0.5 x Neutral + 0.5 x Mixed) / classified responses.")

    ui.section("Trends over time")
    if not c.date.notna().any():
        st.info("This dataset has no usable date column, so trends cannot be shown (dates are never invented). Add a `Date` column "
                "(YYYY-MM-DD or a Google Forms Timestamp), re-upload, and select it on Upload & Data.")
        return
    default = 1 if insights.pick_freq(c.date) == "MS" else 0
    names = ["Weekly", "Monthly"]
    fq = st.radio("Group by", names, index=default, horizontal=True, key="tr_freq")
    freq = charts.FREQ[fq]
    p = insights.period_kpis(c, freq)
    if len(p) < 2:
        st.info("Only one period contains data, so there is no trend yet. Try weekly grouping or widen the date range.")
    l, r = st.columns(2)
    fig = charts.satisfaction_trend(p)
    if fig is not None:
        l.plotly_chart(fig, key="tr_sat", **S)
    r.plotly_chart(charts.trend_chart(c, freq, "counts"), key="tr_vol", **S)
    with st.expander("Numbers behind the trend"):
        st.dataframe(p.assign(period=p["period"].dt.strftime("%Y-%m-%d")).round(1), hide_index=True, **S)
        st.caption("Periods with very few responses give unstable scores; compare the 'responses' column before drawing conclusions.")

    ui.section("Where problems cluster")
    hm = charts.aspect_heatmap(insights.aspect_period_matrix(a, c, freq))
    if hm is None:
        st.info("No aspect mentions with dates in the selected data.")
    else:
        st.plotly_chart(hm, key="tr_heat", **S)
        st.caption("Each cell is the % of that aspect's mentions that were negative in that period (blank = not mentioned).")
