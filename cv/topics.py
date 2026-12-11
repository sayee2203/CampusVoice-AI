"""Keyword, n-gram, frequency and topic analysis. Everything is computed from the uploaded feedback."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .utils import content_tokens


def _uni_bi(text):
    t = content_tokens(text)
    return t + [f"{a} {b}" for a, b in zip(t, t[1:])]


def tfidf_keywords(texts, top_k: int = 3) -> list[str]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts = [str(t) for t in texts]
    try:
        vec = TfidfVectorizer(analyzer=_uni_bi)
        X = vec.fit_transform(texts)
    except ValueError:
        return [""] * len(texts)
    terms = vec.get_feature_names_out()
    out = []
    for i in range(X.shape[0]):
        row = X[i].toarray().ravel()
        idx = row.argsort()[::-1][:top_k]
        out.append(", ".join(terms[j] for j in idx if row[j] > 0))
    return out


def corpus_top_terms(texts, top: int = 20) -> pd.DataFrame:
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        vec = TfidfVectorizer(analyzer=_uni_bi)
        X = vec.fit_transform([str(t) for t in texts])
    except ValueError:
        return pd.DataFrame(columns=["term", "tfidf"])
    m = np.asarray(X.mean(axis=0)).ravel()
    idx = m.argsort()[::-1][:top]
    return pd.DataFrame({"term": vec.get_feature_names_out()[idx], "tfidf": m[idx].round(4)})


def word_freq(texts, top: int = 30) -> pd.DataFrame:
    c = Counter()
    for t in texts:
        c.update(content_tokens(t))
    return pd.DataFrame(c.most_common(top), columns=["word", "count"])


def ngram_counts(texts, n: int = 2, top: int = 20) -> pd.DataFrame:
    c = Counter()
    for t in texts:
        toks = content_tokens(t)
        c.update(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return pd.DataFrame(c.most_common(top), columns=[f"{n}-gram", "count"])


def lda_topics(texts, k: int = 4, seed: int = 42, top_words: int = 8):
    """LDA on the given texts. Returns dict(topics, doc_topic, dominant, note) or dict(error=...)."""
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer
    texts = [str(t) for t in texts]
    usable = [i for i, t in enumerate(texts) if len(content_tokens(t)) >= 2]
    if len(usable) < 8:
        return {"error": "Need at least 8 comments with 2+ meaningful words for topic modelling."}
    k = max(2, min(k, len(usable) // 2))
    try:
        cv = CountVectorizer(analyzer=content_tokens, max_df=1.0 if len(usable) < 20 else 0.85)
        X = cv.fit_transform([texts[i] for i in usable])
    except ValueError:
        return {"error": "Not enough distinct words to build topics."}
    lda = LatentDirichletAllocation(n_components=k, random_state=seed, max_iter=30, learning_method="batch")
    dt = lda.fit_transform(X)
    terms = cv.get_feature_names_out()
    topics = [{"id": i, "words": [terms[j] for j in comp.argsort()[::-1][:top_words]]}
              for i, comp in enumerate(lda.components_)]
    for t in topics:
        t["label"] = f"Topic {t['id'] + 1}: " + ", ".join(t["words"][:4])
    dominant = [-1] * len(texts)
    for row, i in zip(dt, usable):
        dominant[i] = int(row.argmax())
    return {"topics": topics, "doc_topic": dt, "dominant": dominant, "k": k,
            "note": "Topics are discovered from your data by LDA; they are not predefined categories."}


def keybert_keywords(texts, top_n: int = 10):
    """Optional KeyBERT. Returns (DataFrame|None, message)."""
    try:
        from keybert import KeyBERT
    except ImportError:
        return None, "KeyBERT is not installed (pip install keybert). It also downloads a sentence-transformer model."
    try:
        kb = KeyBERT()
        res = kb.extract_keywords(" ".join(str(t) for t in texts)[:20000], keyphrase_ngram_range=(1, 2), top_n=top_n)
        return pd.DataFrame(res, columns=["keyphrase", "score"]), "ok"
    except Exception as e:
        return None, f"KeyBERT failed ({type(e).__name__}): {str(e)[:150]}"


def wordcloud_figure(freq: dict):
    """Optional word cloud (needs `wordcloud`); returns a matplotlib figure or None. Latin-script words only."""
    try:
        from wordcloud import WordCloud
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    ascii_freq = {w: c for w, c in freq.items() if w.isascii()}
    if not ascii_freq:
        return None
    wc = WordCloud(width=900, height=400, background_color="white", random_state=42).generate_from_frequencies(ascii_freq)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    return fig


def complaints_and_praise(agg: pd.DataFrame, top: int = 8):
    """Evidence-based lists from aspect-level results: (complaints_df, praise_df)."""
    cols_c = ["Aspect", "Negative mentions", "Share negative", "Example", "Common phrases"]
    cols_p = ["Aspect", "Positive mentions", "Share positive", "Example", "Common phrases"]
    if agg.empty:
        return pd.DataFrame(columns=cols_c), pd.DataFrame(columns=cols_p)

    def build(label, cols):
        rows = []
        for asp, g in agg.groupby("aspect"):
            sel = g[g["label"] == label]
            if sel.empty:
                continue
            ev = list(sel["evidence"])
            phrases = Counter()
            for e in ev:
                toks = content_tokens(e)
                phrases.update(" ".join(toks[i:i + 2]) for i in range(len(toks) - 1))
            rows.append([asp, len(sel), f"{100 * len(sel) / len(g):.0f}%", ev[0][:140],
                         ", ".join(p for p, c in phrases.most_common(3) if c >= 1)])
        df = pd.DataFrame(rows, columns=cols)
        return df.sort_values(cols[1], ascending=False).head(top).reset_index(drop=True) if len(df) else df
    return build("Negative", cols_c), build("Positive", cols_p)
