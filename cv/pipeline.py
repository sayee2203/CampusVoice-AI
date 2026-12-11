"""End-to-end analysis: language -> (translation) -> sentiment -> aspects -> emotion -> keywords."""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import aspects as asp
from .config import DEFAULT_PROFILE
from .emotion import analyze_emotions
from .languages import NON_ENGLISH, detect_language, label as lang_label, translate_to_english
from .sentiment import DEFAULT_HF_MODEL, analyze_texts
from .topics import tfidf_keywords

MIXED_THRESHOLD = 0.2   # a clause must lean this far (|score|) to count as clearly positive/negative


@dataclass
class Settings:
    sentiment_engine: str = "vader"          # vader | transformer
    hf_sentiment_model: str = DEFAULT_HF_MODEL
    emotion_engine: str = "lexicon"          # lexicon | transformer
    translate: bool = False
    profile: str = DEFAULT_PROFILE

    def key(self):
        return tuple(asdict(self).values())


def profile_signature(profile_aspects: dict) -> str:
    return repr(sorted((a, tuple(k)) for a, k in profile_aspects.items()))


def run_analysis(df: pd.DataFrame, settings: Settings, profile_aspects: dict, progress=None) -> dict:
    def step(msg):
        if progress:
            progress(msg)

    out = df.reset_index(drop=True).copy()
    texts = out["feedback"].astype(str).tolist()
    given = out["language_given"].tolist() if "language_given" in out.columns else [None] * len(out)
    notes: list[str] = []

    step("Detecting languages...")
    codes = [detect_language(t, g) for t, g in zip(texts, given)]
    out.insert(0, "comment_idx", range(len(out)))
    out["language_code"] = codes
    out["language"] = [lang_label(c) for c in codes]

    translations = None
    if settings.translate and any(c in NON_ENGLISH for c in codes):
        step("Translating non-English comments...")
        translations, status = translate_to_english(texts, codes)
        if status != "ok":
            notes.append(status)
    out["english_translation"] = [t or "" for t in (translations or [None] * len(out))]

    step("Scoring sentiment...")
    res, n1 = analyze_texts(texts, codes, translations, settings.sentiment_engine, settings.hf_sentiment_model)
    notes += n1
    out["sentiment_whole"] = [r.label for r in res]
    out["sentiment_score"] = [r.score for r in res]
    out["sentiment_confidence"] = [r.confidence for r in res]
    out["sentiment_engine"] = [r.engine for r in res]
    out["sentiment_vader"] = np.nan
    out["sentiment_transformer"] = np.nan
    out["confidence_transformer"] = np.nan
    col = "sentiment_transformer" if settings.sentiment_engine == "transformer" else "sentiment_vader"
    out[col] = out["sentiment_whole"]

    step("Aspect-based sentiment...")
    seg_notes: list[str] = []

    def scorer(seg_texts, seg_codes):
        tr = None
        if settings.translate and any(c in NON_ENGLISH for c in seg_codes):
            tr, _ = translate_to_english(seg_texts, seg_codes)
        r, n = analyze_texts(seg_texts, seg_codes, tr, settings.sentiment_engine, settings.hf_sentiment_model)
        seg_notes.extend(n)
        return r

    compiled = asp.compile_profile(profile_aspects)
    rows, segs = asp.analyze_aspects(texts, compiled, scorer, codes)
    agg = asp.aggregate_by_comment(rows)

    # overall label: Mixed when clearly positive AND clearly negative clauses coexist
    final = []
    for i, base in enumerate(out["sentiment_whole"]):
        s = segs[segs.comment_idx == i] if not segs.empty else segs
        pos = ((s.label == "Positive") & (s.score.fillna(0) >= MIXED_THRESHOLD)).any() if len(s) else False
        neg = ((s.label == "Negative") & (s.score.fillna(0) <= -MIXED_THRESHOLD)).any() if len(s) else False
        final.append("Mixed" if pos and neg else base)
    out["sentiment"] = final
    summaries, tags = {}, {}
    for ci, g in agg.groupby("comment_idx"):
        summaries[ci] = "; ".join(f"{a}: {l}" for a, l in zip(g.aspect, g.label))
        tags[ci] = "|".join(g.aspect)
    out["aspects_summary"] = [summaries.get(i, "(no aspect detected)") for i in out.comment_idx]
    out["aspect_tags"] = [tags.get(i, "") for i in out.comment_idx]
    notes += list(dict.fromkeys(seg_notes))

    step("Detecting emotions...")
    emo, n2 = analyze_emotions(texts, codes, translations, settings.emotion_engine)
    notes += n2
    out["emotion"] = [e.label for e in emo]
    out["emotion_confidence"] = [e.confidence for e in emo]
    out["emotion_engine"] = [e.engine for e in emo]

    step("Extracting keywords...")
    out["keywords"] = tfidf_keywords(texts)

    # also keep a VADER baseline for the comparison page (cheap, English/translated text only)
    if settings.sentiment_engine == "transformer":
        vres, _ = analyze_texts(texts, codes, translations, "vader")
        out["sentiment_vader"] = [r.label for r in vres]
        out["score_vader"] = [r.score for r in vres]

    return {
        "comments": out, "aspects": agg, "aspect_rows": rows, "segments": segs,
        "emotion_scores": [e.scores for e in emo],
        "notes": list(dict.fromkeys(notes)), "settings": settings, "profile": settings.profile,
        "aspect_names": list(profile_aspects), "settings_key": settings.key(),
        "profile_sig": profile_signature(profile_aspects), "generated": time.strftime("%Y-%m-%d %H:%M"),
        "run_id": int(time.time() * 1000) % 10_000_000,
    }


def add_transformer_comparison(results: dict, settings: Settings) -> list[str]:
    """Compute transformer predictions for the comparison page (loads the model on first use)."""
    c = results["comments"]
    texts = c["feedback"].astype(str).tolist()
    codes = c["language_code"].tolist()
    tr = [t or None for t in c["english_translation"]]
    res, notes = analyze_texts(texts, codes, tr, "transformer", settings.hf_sentiment_model)
    ok = any(r.engine.startswith("transformer") for r in res)
    if ok:
        c["sentiment_transformer"] = [r.label if r.engine.startswith("transformer") else np.nan for r in res]
        c["confidence_transformer"] = [r.confidence if r.engine.startswith("transformer") else np.nan for r in res]
        vres, _ = analyze_texts(texts, codes, tr, "vader")
        c["sentiment_vader"] = [r.label for r in vres]
        c["score_vader"] = [r.score for r in vres]
    return notes
