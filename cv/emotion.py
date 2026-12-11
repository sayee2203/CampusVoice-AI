"""Emotion detection: pretrained English transformer (optional) with a lexicon fallback.

Sentiment (positive/negative) and emotion are different things; the label sets are kept separate.
The transformer model (j-hartmann/emotion-english-distilroberta-base) is English only, so Hindi/Marathi
text is analysed on an English translation when available, otherwise with the small word-list fallback.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .languages import NON_ENGLISH
from .sentiment import hf_status, is_too_short
from .utils import cache_resource, nfc, tokenize

HF_EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
HF_EMOTION_LABELS = ["Anger", "Disgust", "Fear", "Joy", "Neutral", "Sadness", "Surprise"]

try:  # reuse the v1 lexicon so both versions stay consistent
    from nlp_pipeline import EMOTIONS as _V1, EMOTION_PRIORITY as PRIORITY
    LEXICON = {k: list(v) for k, v in _V1.items()}
except Exception:
    PRIORITY = ["Anger", "Frustration", "Sadness", "Worry", "Joy"]
    LEXICON = {
        "Joy": "excellent great love happy helpful amazing wonderful enjoy enjoyed enjoyable clear supportive good inspiring useful polite".split(),
        "Frustration": "slow waiting frustrating disconnecting poor broken delay irritating expensive useless outdated irregular late mess waste stressful dirty crowded unclean rush rushed".split(),
        "Anger": "terrible worst unacceptable angry rude disgusting ridiculous".split(),
        "Sadness": "disappointed sad unhappy upset miss lonely".split(),
        "Worry": "worried concern concerned afraid anxious hope fear uncertain".split(),
    }
LEXICON = {k: list(v) for k, v in LEXICON.items()}
# a few Hindi / Marathi / Hinglish cues (low reliability)
LEXICON["Joy"] += "अच्छा बढ़िया शानदार मददगार छान चांगले उत्तम मस्त badhiya accha".split()
LEXICON["Frustration"] += "खराब धीमा बेकार वाईट त्रास महंगा kharab bekar".split()
LEXICON["Anger"] += "गुस्सा राग".split()
LEXICON["Sadness"] += "दुखी निराश".split()
LEXICON["Worry"] += "चिंता काळजी डर".split()
LEXICON = {k: {nfc(w) for w in v} for k, v in LEXICON.items()}


@dataclass
class EmotionResult:
    label: str
    confidence: float | None = None
    scores: dict = field(default_factory=dict)
    engine: str = ""
    note: str = ""


def lexicon_emotion(text) -> EmotionResult:
    toks = set(tokenize(text))
    toks |= {t[:-1] for t in toks if t.endswith("s")}
    sc = {e: len(toks & words) for e, words in LEXICON.items()}
    prio = {e: i for i, e in enumerate(PRIORITY)}
    best = max(sc, key=lambda e: (sc[e], -prio.get(e, 99)))
    total = sum(sc.values())
    if sc[best] == 0:
        return EmotionResult("Neutral", None, {}, "word-list", "no emotion words found")
    return EmotionResult(best, None, {e: v / total for e, v in sc.items() if v}, "word-list (fallback)")


@cache_resource
def load_emotion_model():
    from transformers import pipeline
    return pipeline("text-classification", model=HF_EMOTION_MODEL, top_k=None, truncation=True, max_length=256)


def analyze_emotions(texts, codes=None, translations=None, engine="lexicon"):
    """Returns (list[EmotionResult], notes)."""
    n = len(texts)
    codes = codes or ["en"] * n
    translations = translations or [None] * n
    notes, results = [], [None] * n
    use_hf = engine == "transformer"
    if use_hf:
        ok, msg = hf_status()
        if not ok:
            notes.append(f"Emotion transformer unavailable - using the word-list fallback. {msg}")
            use_hf = False
    jobs, lex_nonen = [], 0
    for i, t in enumerate(texts):
        c = codes[i]
        if is_too_short(t):
            results[i] = EmotionResult("Neutral", None, {}, "skipped", "text too short or empty")
        elif use_hf and c not in NON_ENGLISH:
            jobs.append((i, str(t)))
        elif use_hf and translations[i]:
            jobs.append((i, translations[i]))
        else:
            results[i] = lexicon_emotion(t)
            lex_nonen += c in NON_ENGLISH
    if jobs:
        try:
            raw = load_emotion_model()([t for _, t in jobs], batch_size=16)
            for (i, _), item in zip(jobs, raw):
                d = {x["label"].title(): float(x["score"]) for x in (item if isinstance(item, list) else [item])}
                best = max(d, key=d.get)
                results[i] = EmotionResult(best, d[best], d, "transformer (emotion-english-distilroberta)")
        except Exception as e:
            notes.append(f"Emotion transformer failed ({type(e).__name__}: {str(e)[:120]}). Word-list fallback used.")
            for i, _ in jobs:
                results[i] = lexicon_emotion(texts[i])
    if use_hf and lex_nonen:
        notes.append(f"{lex_nonen} non-English comment(s) had no English translation, so the English emotion model was not used for them.")
    if not use_hf:
        notes.append("Emotion labels come from the word-list fallback (Joy, Frustration, Anger, Sadness, Worry, Neutral). "
                     "Select the transformer in Settings for Joy/Sadness/Anger/Fear/Surprise/Disgust/Neutral.")
    return results, notes
