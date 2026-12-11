"""Web Scraping Lab (NLP Assignment 1) and Word2Vec Lab. Both are separate from the feedback dataset."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from . import charts, ui_common as ui
from .embeddings import (gensim_available, preprocess, project_2d, tfidf_similar_words, train_ppmi_svd, train_word2vec)
from .scraping import ScrapeError, analyze_text, clean_tokens, fetch_page

S = ui.S


def page_scraping():
    ss = st.session_state
    st.title("Web Scraping Lab")
    st.caption("NLP Assignment 1 demo. This lab is isolated: scraped text is never added to your feedback dataset.")
    st.warning("Only scrape pages you are allowed to use. The tool honours robots.txt, waits between requests, and never bypasses logins, "
               "CAPTCHAs or paywalls. Respect each site's terms and copyright.")
    url = st.text_input("Public webpage URL", placeholder="https://example.com/article", key="sc_url")
    c1, c2 = st.columns(2)
    robots = c1.checkbox("Respect robots.txt", value=True, disabled=True, help="Always on in this lab.")
    timeout = c2.slider("Timeout (seconds)", 5, 30, 10, key="sc_to")
    if st.button("Fetch page", type="primary", key="sc_go"):
        try:
            with st.spinner("Fetching..."):
                ss.scrape = fetch_page(url, timeout=timeout, respect_robots=True)
            ss.scrape_an = None
        except ScrapeError as e:
            ss.scrape = None
            st.error(str(e))
    page = ss.get("scrape")
    if not page:
        st.info("Enter a URL and click Fetch page.")
        return
    st.success(f"Fetched {page['url']} (HTTP {page['status']}) on {page['fetched']}. {page['robots']}")
    if page["truncated"]:
        st.warning("The page was larger than 2 MB and was truncated.")
    st.subheader(page["title"])
    if page["headings"]:
        with st.expander(f"Headings ({len(page['headings'])})"):
            for h in page["headings"][:60]:
                st.write("- " + h)
    st.text_area("Extracted text (preview)", page["text"][:5000], height=200, disabled=True, key="sc_prev")
    st.subheader("Clean, tokenize and analyse")
    o1, o2, o3 = st.columns(3)
    low = o1.checkbox("Lowercase", True, key="sc_low")
    stop = o2.checkbox("Remove stop-words", True, key="sc_stop")
    num = o3.checkbox("Remove numbers", True, key="sc_num")
    toks = clean_tokens(page["text"], low, stop, num)
    st.caption(f"{len(toks)} tokens after cleaning. First 40: " + ", ".join(toks[:40]))
    if st.button("Analyse extracted text", key="sc_an"):
        with st.spinner("Analysing..."):
            ss.scrape_an = analyze_text(page["text"])
    an = ss.get("scrape_an")
    if an:
        m = st.columns(4)
        m[0].metric("Words", an["words"]); m[1].metric("Sentences", an["sentences"])
        m[2].metric("Unique words", an["unique_words"])
        m[3].metric("Avg sentiment", "n/a" if an["avg_score"] is None else f"{an['avg_score']:.2f}")
        l, r = st.columns(2)
        l.write("Most frequent words"); l.dataframe(an["top_words"], hide_index=True, **S)
        r.write("Top TF-IDF keywords (by sentence)")
        r.dataframe(an["keywords"], hide_index=True, **S) if len(an["keywords"]) else r.info("Needs more than one sentence.")
        st.write(f"Sentence sentiment (first {an['analysed_sentences']} sentences): {an['sentiment_counts']}")
        for n in an["notes"]:
            st.warning(n)
        st.dataframe(an["sentences_df"], hide_index=True, height=240, **S)
        d1, d2 = st.columns(2)
        d1.download_button("Download text (TXT)", page["text"].encode("utf-8"), "scraped_text.txt", key="sc_txt")
        d2.download_button("Download analysis (CSV)", an["sentences_df"].to_csv(index=False).encode("utf-8-sig"), "scraped_analysis.csv", key="sc_csv")


def page_word2vec():
    ss = st.session_state
    st.title("Word2Vec Embeddings Lab")
    with st.expander("What is happening here?", expanded=True):
        st.markdown(
            "Word2Vec learns one **static** vector per word from the text you give it (CBOW predicts a word from its context; "
            "Skip-gram predicts the context from a word). On a small set of short comments the neighbours can be noisy. "
            "No pretrained embeddings are loaded - everything is learned from the corpus below.")
    src = st.radio("Training text", ["Current feedback (after sidebar filters)", "Paste my own text"], horizontal=True, key="w_src")
    if src.startswith("Current"):
        f = ui.current_filtered()
        if f is None or f["comments"].empty:
            st.info("Analyse some feedback first (or choose 'Paste my own text').")
            return
        texts = f["comments"].feedback.tolist()
    else:
        texts = st.text_area("Text (one comment or sentence per line)", height=160, key="w_text").splitlines()
    sents = preprocess(texts)
    st.caption(f"{len(sents)} usable sentences, {sum(len(s) for s in sents)} tokens.")
    have = gensim_available()
    if not have:
        st.warning("`gensim` is not installed (it does not support the newest Python versions yet). Use Python 3.12 and `pip install gensim` "
                   "for real Word2Vec, or tick the fallback below, which uses PPMI + SVD and is clearly labelled as NOT Word2Vec.")
    c1, c2, c3, c4 = st.columns(4)
    algo = c1.selectbox("Algorithm", ["CBOW", "Skip-gram"], key="w_algo", disabled=not have)
    dim = c2.slider("Vector size", 10, 200, 50, 10, key="w_dim")
    win = c3.slider("Window", 1, 10, 3, key="w_win")
    mc = c4.slider("Min word frequency", 1, 10, 2, key="w_mc")
    ep = st.slider("Epochs", 5, 200, 50, 5, key="w_ep", disabled=not have)
    fb = st.checkbox("Use the PPMI + SVD fallback (not Word2Vec)", value=not have, disabled=not have, key="w_fb")
    sig = (tuple(map(tuple, sents)).__hash__(), algo, dim, win, mc, ep, have and not fb)
    if st.button("Train embeddings", type="primary", key="w_train"):
        try:
            with st.spinner("Training..."):
                if have and not fb:
                    ss.w2v = train_word2vec(sents, int(algo == "Skip-gram"), dim, win, mc, ep)
                else:
                    ss.w2v = train_ppmi_svd(sents, dim, win, mc)
            ss.w2v_sents = sents
        except Exception as e:
            ss.w2v = None
            st.error(f"Training failed: {e}")
    m = ss.get("w2v")
    if m is None:
        return
    st.success(f"Model: **{m.kind}** (trained once; it is not retrained when you interact with the page).")
    k = st.columns(3)
    k[0].metric("Vocabulary size", len(m.vocab)); k[1].metric("Embedding dimensions", m.dim); k[2].metric("Sentences", len(ss.w2v_sents))
    if len(m.vocab) < 30:
        st.warning("Very small vocabulary: similar-word results will not be meaningful. Use more text.")
    word = st.selectbox("Find words similar to", m.vocab[:200], key="w_q")
    l, r = st.columns(2)
    l.write(f"**{m.kind}** neighbours"); l.dataframe(m.most_similar(word), hide_index=True, **S)
    r.write("**TF-IDF** neighbours (bag-of-words baseline)")
    try:
        r.dataframe(tfidf_similar_words(ss.w2v_sents, word), hide_index=True, **S)
    except KeyError as e:
        r.info(str(e))
    st.caption("Comparison: TF-IDF links words that appear in the same comments; embeddings link words used in similar contexts. "
               "Contextual models (e.g. BERT sentence embeddings) go further by giving each word a different vector per sentence - not included here.")
    meth = st.radio("2-D projection", ["PCA", "t-SNE"], horizontal=True, key="w_proj")
    try:
        st.plotly_chart(charts.embedding_scatter(project_2d(m, meth)), key="w_plot", **S)
    except ValueError as e:
        st.info(str(e))
