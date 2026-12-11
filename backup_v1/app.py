import pandas as pd
import plotly.express as px
import streamlit as st

import nlp_pipeline as nlp

st.set_page_config(page_title="CampusVoice AI", layout="wide")
st.title("CampusVoice AI")
st.caption("Student feedback analysis: topics, sentiment, emotion and recommended actions. Anonymous data only.")

tab_single, tab_batch = st.tabs(["Analyse one comment", "Dashboard (CSV upload)"])

# ---------------- Single comment ----------------
with tab_single:
    text = st.text_area("Student feedback", height=120, value=(
        "The faculty is very supportive, but the computer laboratory has slow systems "
        "and poor internet connectivity. I hope the college fixes this soon."))
    if st.button("Analyse") and text.strip():
        one = nlp.analyze(pd.DataFrame({"feedback": [text]}))
        r = one.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Sentiment", r["sentiment"])
        c2.metric("Emotion", r["emotion"])
        c3.metric("Language", r["language"])
        st.write("**Key phrases:**", r["keywords"])
        st.write("**Aspect sentiment:**", {k: round(v, 2) for k, v in r["aspects"].items()})
        st.write("**Entities:**", r["entities"] or "none found")
        st.write("**POS tags:**", nlp.pos_tags(text)[:15])
        st.write("**Sequence log-probability:**", r["log_prob"])

# ---------------- Batch dashboard ----------------
with tab_batch:
    up = st.file_uploader("Upload CSV (needs a text column)", type="csv")
    if up is None:
        st.info("Try the included sample_feedback.csv (synthetic data).")
    else:
        raw = pd.read_csv(up)
        col = st.selectbox("Which column holds the feedback?", raw.columns,
                           index=list(raw.columns).index("feedback") if "feedback" in raw.columns else 0)
        k = st.slider("LDA topics", 2, 8, 4)
        df = nlp.analyze(raw.rename(columns={col: "feedback"}), num_topics=k)

        a, b = st.columns(2)
        a.plotly_chart(px.pie(df, names="sentiment", title="Sentiment distribution"), use_container_width=True)
        b.plotly_chart(px.histogram(df, x="emotion", title="Emotion distribution"), use_container_width=True)

        st.subheader("Aspect-level satisfaction")
        rec = nlp.recommendations(df)
        if rec.empty:
            st.write("Not enough aspect mentions yet.")
        else:
            st.plotly_chart(px.bar(rec, x="Aspect", y="Negative %", title="% negative mentions per aspect"),
                            use_container_width=True)
            st.dataframe(rec, use_container_width=True)

        st.subheader("Recurring phrases")
        ph = pd.DataFrame(nlp.frequent_phrases(df["feedback"].tolist(), n=2), columns=["Phrase", "Count"])
        st.dataframe(ph, use_container_width=True)

        st.subheader("LDA topics")
        st.write(df["lda_topic"].value_counts())

        st.subheader("Analysed feedback")
        show = df.drop(columns=["lemmas"]).copy()
        show["aspects"] = show["aspects"].astype(str)
        st.dataframe(show, use_container_width=True)
        st.download_button("Download analysed CSV", show.to_csv(index=False), "campusvoice_results.csv")
