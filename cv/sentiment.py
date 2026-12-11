"""Sentiment: VADER baseline, optional Hugging Face classifier, basic Hindi/Marathi word-list fallback.

Important: VADER is English-only. For Hindi/Marathi/Hinglish the app uses (in order) a multilingual
transformer, VADER on an English translation, or a small word-list flagged as low reliability.
Nothing here is trained on your data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .languages import NON_ENGLISH
from .utils import cache_resource, nfc, tokenize


@dataclass
class SentimentResult:
    label: str                       # Positive / Neutral / Negative / Unclear
    score: Optional[float] = None    # signed, -1..1
    confidence: Optional[float] = None
    engine: str = ""
    note: str = ""


HF_SENTIMENT_MODELS = {
    "Multilingual - XLM-T (~1.1 GB, Hindi supported)": {
        "id": "cardiffnlp/twitter-xlm-roberta-base-sentiment", "multilingual": True},
    "English - Twitter RoBERTa (~500 MB)": {
        "id": "cardiffnlp/twitter-roberta-base-sentiment-latest", "multilingual": False},
}
DEFAULT_HF_MODEL = next(iter(HF_SENTIMENT_MODELS))

TYPO_MAP = {"gud": "good", "excelent": "excellent", "terible": "terrible", "awsome": "awesome", "helful": "helpful",
            "frustating": "frustrating", "internt": "internet", "wrst": "worst", "slw": "slow", "pls": "please",
            "bad": "bad", "gr8": "great", "nyc": "nice", "teh": "the"}


def normalize_text(text) -> str:
    t = re.sub(r"http\S+|@\w+", " ", str(text or ""))
    t = re.sub(r"(.)\1{3,}", r"\1\1", t)  # sooooo -> soo
    return re.sub(r"\b[a-zA-Z0-9]+\b", lambda m: TYPO_MAP.get(m.group(0).lower(), m.group(0)), t).strip()


def is_too_short(text) -> bool:
    return sum(c.isalpha() for c in str(text or "")) < 2


def label_from_score(c: float, t: float = 0.05) -> str:
    return "Positive" if c >= t else "Negative" if c <= -t else "Neutral"


# ---------- VADER ----------
@cache_resource
def get_vader():
    try:
        from nlp_pipeline import VADER  # reuse v1 analyser (includes the campus-specific lexicon)
        return VADER
    except Exception:
        pass
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except Exception:
        return None


def vader_result(text, analyzer=None, engine="VADER") -> SentimentResult:
    analyzer = analyzer or get_vader()
    if analyzer is None:
        return SentimentResult("Unclear", None, None, engine, "vaderSentiment is not installed")
    c = analyzer.polarity_scores(normalize_text(text))["compound"]
    return SentimentResult(label_from_score(c), c, None, engine)


# ---------- basic Hindi / Marathi / Hinglish word list (LOW reliability) ----------
_POS = {nfc(w) for w in """अच्छा अच्छे अच्छी बढ़िया शानदार मददगार बेहतरीन उपयोगी स्वच्छ स्वच्छता सफाई छान चांगले चांगला चांगली चांगल
उपयुक्त उत्तम मस्त खुश आनंद समाधान accha achha acha achhe acche badhiya mast safai clean helpful excellent great good
sundar सुंदर""".split()}
_NEG = {nfc(w) for w in """खराब बेकार धीमा धीमी गंदा गंदी गंदगी महंगा महंगी निराश वाईट महाग त्रास कठीण परेशान शिकायत
kharab bekar bura buri ganda gandi mehnga mehngi slow vait dirty bad poor terrible worst""".split()}
_NEGATORS = {nfc(w) for w in "नहीं नही नाही नको न nahi nahin nai not no never".split()}


def basic_lexicon_result(text) -> SentimentResult:
    toks = tokenize(text)
    s = hits = 0
    for i, t in enumerate(toks):
        pol = 1 if t in _POS else -1 if t in _NEG else 0
        if pol:
            window = toks[max(0, i - 2):i] + toks[i + 1:i + 3]
            if any(w in _NEGATORS for w in window):
                pol = -pol
            s += pol
            hits += 1
    eng = "basic Hindi/Marathi word-list (low reliability)"
    if not hits:
        return SentimentResult("Unclear", None, None, eng, "no known sentiment words found")
    label = "Positive" if s > 0 else "Negative" if s < 0 else "Neutral"
    return SentimentResult(label, s / hits, None, eng)


# ---------- Hugging Face ----------
def hf_status():
    try:
        import transformers  # noqa: F401
        return True, "transformers is installed"
    except Exception as e:
        return False, f"transformers/torch not installed ({type(e).__name__}). Run: pip install transformers torch"


@cache_resource
def load_hf_classifier(model_id: str):
    from transformers import pipeline
    return pipeline("text-classification", model=model_id, top_k=None, truncation=True, max_length=256)


def _norm_label(lbl: str) -> str:
    l = lbl.lower()
    if "pos" in l or l == "label_2":
        return "Positive"
    if "neg" in l or l == "label_0":
        return "Negative"
    return "Neutral"


def hf_sentiment(texts, model_id: str, batch_size: int = 16, engine: str = "") -> list[SentimentResult]:
    clf = load_hf_classifier(model_id)
    raw = clf(list(texts), batch_size=batch_size)
    out = []
    for item in raw:
        probs = {}
        for d in (item if isinstance(item, list) else [item]):
            probs[_norm_label(d["label"])] = probs.get(_norm_label(d["label"]), 0) + float(d["score"])
        label = max(probs, key=probs.get)
        out.append(SentimentResult(label, probs.get("Positive", 0) - probs.get("Negative", 0), probs[label],
                                   engine or f"transformer ({model_id.split('/')[-1]})"))
    return out


# ---------- router ----------
def analyze_texts(texts, codes=None, translations=None, engine="vader", hf_model=DEFAULT_HF_MODEL):
    """Score texts. Returns (list[SentimentResult], notes). Falls back gracefully; never raises for model problems."""
    n = len(texts)
    codes = codes or ["en"] * n
    translations = translations or [None] * n
    notes: list[str] = []
    results: list = [None] * n
    meta = HF_SENTIMENT_MODELS.get(hf_model)
    use_hf = engine == "transformer"
    if use_hf:
        ok, msg = hf_status()
        if not ok or meta is None:
            notes.append(f"Transformer unavailable - using VADER instead. {msg if not ok else 'Unknown model.'}")
            use_hf = False
    vader = get_vader()
    if vader is None:
        notes.append("vaderSentiment is not installed: English baseline unavailable (pip install vaderSentiment).")
    counters = {"lex": 0, "trans": 0, "mr": 0}

    def classic(i):
        t, c, tr = texts[i], codes[i], translations[i]
        if c not in NON_ENGLISH:
            return vader_result(t, vader)
        if tr:
            counters["trans"] += 1
            return vader_result(tr, vader, "VADER on machine translation")
        counters["lex"] += 1
        return basic_lexicon_result(t)

    def wants_hf(i):
        c = codes[i]
        return use_hf and (c not in NON_ENGLISH or meta["multilingual"] or bool(translations[i]))

    jobs = []
    for i, t in enumerate(texts):
        if is_too_short(t):
            results[i] = SentimentResult("Unclear", None, None, "skipped", "text too short or empty")
        elif wants_hf(i):
            c = codes[i]
            if c in NON_ENGLISH and meta["multilingual"]:
                text_in = str(t)
                if c in ("mr", "mixed", "romanized"):
                    counters["mr"] += 1
            elif c in NON_ENGLISH:
                text_in = translations[i]
            else:
                text_in = normalize_text(t)
            jobs.append((i, text_in))
        else:
            results[i] = classic(i)
    if jobs:
        try:
            out = hf_sentiment([t for _, t in jobs], meta["id"])
            for (i, _), r in zip(jobs, out):
                results[i] = r
        except Exception as e:  # download failure, out of memory, offline...
            notes.append(f"Transformer failed ({type(e).__name__}: {str(e)[:120]}). VADER/word-list used instead.")
            for i, _ in jobs:
                results[i] = classic(i)
    if counters["lex"]:
        notes.append("Some non-English text was scored with a basic word-list (low reliability). "
                     "Use the multilingual transformer or enable translation in Settings for better results.")
    if counters["trans"]:
        notes.append("Some non-English text was scored on machine translations (may lose nuance).")
    if counters["mr"]:
        notes.append("XLM-T lists Hindi among its fine-tuned languages but not Marathi: Marathi/Hinglish results may be less reliable.")
    return results, notes
