"""Word-embedding lab: Word2Vec (gensim) with a clearly-labelled PPMI+SVD fallback, plus TF-IDF comparison.

Word2Vec learns STATIC word vectors from the corpus you give it, so on a few hundred short comments the
neighbours can be noisy. No pretrained vectors are loaded unless you add that yourself.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .utils import content_tokens


@dataclass
class EmbeddingModel:
    kind: str                     # "Word2Vec (CBOW)" | "Word2Vec (Skip-gram)" | "PPMI + SVD (fallback, not Word2Vec)"
    vocab: list
    vectors: np.ndarray
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        self.index = {w: i for i, w in enumerate(self.vocab)}

    @property
    def dim(self):
        return int(self.vectors.shape[1])

    def most_similar(self, word: str, topn: int = 8) -> pd.DataFrame:
        word = word.lower().strip()
        if word not in self.index:
            raise KeyError(f"'{word}' is not in the vocabulary.")
        v = self.vectors
        norms = np.linalg.norm(v, axis=1) + 1e-12
        sims = (v @ v[self.index[word]]) / (norms * norms[self.index[word]])
        order = [i for i in sims.argsort()[::-1] if self.vocab[i] != word][:topn]
        return pd.DataFrame({"word": [self.vocab[i] for i in order], "cosine similarity": [round(float(sims[i]), 3) for i in order]})


def preprocess(texts) -> list[list[str]]:
    return [t for t in (content_tokens(x) for x in texts) if len(t) >= 2]


def gensim_available() -> bool:
    try:
        import gensim  # noqa: F401
        return True
    except Exception:
        return False


def train_word2vec(sentences, sg=0, vector_size=50, window=3, min_count=2, epochs=50, seed=42) -> EmbeddingModel:
    from gensim.models import Word2Vec
    m = Word2Vec(sentences=sentences, vector_size=vector_size, window=window, min_count=min_count, sg=sg,
                 epochs=epochs, workers=1, seed=seed)  # workers=1 + seed => reproducible
    kind = "Word2Vec (Skip-gram)" if sg else "Word2Vec (CBOW)"
    return EmbeddingModel(kind, list(m.wv.index_to_key), np.array(m.wv.vectors),
                          dict(vector_size=vector_size, window=window, min_count=min_count, epochs=epochs, sg=sg))


def train_ppmi_svd(sentences, vector_size=50, window=3, min_count=2, seed=42) -> EmbeddingModel:
    from sklearn.decomposition import TruncatedSVD
    counts = Counter(w for s in sentences for w in s)
    vocab = [w for w, c in counts.most_common() if c >= min_count]
    if len(vocab) < 4:
        raise ValueError("Not enough repeated words. Lower 'minimum word frequency' or add more text.")
    idx = {w: i for i, w in enumerate(vocab)}
    co = np.zeros((len(vocab), len(vocab)))
    for s in sentences:
        ids = [idx[w] for w in s if w in idx]
        for i, a in enumerate(ids):
            for b in ids[max(0, i - window):i] + ids[i + 1:i + 1 + window]:
                co[a, b] += 1
    total = co.sum() + 1e-12
    pw = co.sum(axis=1, keepdims=True) / total
    pc = co.sum(axis=0, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((co / total) / (pw @ pc))
    ppmi = np.nan_to_num(np.maximum(pmi, 0), nan=0, posinf=0, neginf=0)
    k = max(2, min(vector_size, len(vocab) - 1))
    vec = TruncatedSVD(n_components=k, random_state=seed).fit_transform(ppmi)
    return EmbeddingModel("PPMI + SVD (fallback, not Word2Vec)", vocab, vec,
                          dict(vector_size=k, window=window, min_count=min_count))


def project_2d(model: EmbeddingModel, method: str = "pca", n_words: int = 60, seed: int = 42) -> pd.DataFrame:
    n = min(n_words, len(model.vocab))
    if n < 5:
        raise ValueError("At least 5 words are needed for a 2-D plot.")
    X = model.vectors[:n]
    if method == "t-SNE":
        from sklearn.manifold import TSNE
        xy = TSNE(n_components=2, perplexity=max(2, min(30, n - 1)), random_state=seed, init="pca").fit_transform(X)
    else:
        from sklearn.decomposition import PCA
        xy = PCA(n_components=2, random_state=seed).fit_transform(X)
    return pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "word": model.vocab[:n]})


def tfidf_similar_words(sentences, word: str, topn: int = 8) -> pd.DataFrame:
    """Neighbours using TF-IDF term-document vectors (bag-of-words baseline for comparison)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    vec = TfidfVectorizer(analyzer=lambda doc: doc)
    X = vec.fit_transform(sentences).T.tocsr()
    terms = list(vec.get_feature_names_out())
    word = word.lower().strip()
    if word not in terms:
        raise KeyError(f"'{word}' is not in the TF-IDF vocabulary.")
    sims = cosine_similarity(X[terms.index(word)], X).ravel()
    order = [i for i in sims.argsort()[::-1] if terms[i] != word][:topn]
    return pd.DataFrame({"word": [terms[i] for i in order], "cosine similarity": [round(float(sims[i]), 3) for i in order]})
