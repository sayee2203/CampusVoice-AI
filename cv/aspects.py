"""Aspect-based sentiment analysis (ABSA): transparent keyword detection + clause-level sentiment.

How it works (and its limits):
1. The comment is split into clauses (sentences, then at "but/however/लेकिन/पण...").
2. A clause containing several aspects is split at "and", commas, "&", "और", "आणि" when each side names a
   different aspect ("hostel food is bad and the Wi-Fi is slow").
3. Aspects are found with the editable keyword lists (longest match wins: "hostel food" beats "hostel" and "food").
4. Each segment is scored on its own and the result is attached to the aspects it mentions.
Limitations: keyword matching misses aspects described without a listed keyword, and sarcasm or long-range
references ("it" / "this one") are not understood. Add keywords in Settings to improve coverage.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .utils import DEV, WB_L, WB_R, clauses, content_tokens, nfc, normalize_token, tokenize

ASPECT_COLS = ["comment_idx", "aspect", "keyword", "segment", "label", "score", "confidence", "engine"]
SEGMENT_COLS = ["comment_idx", "segment", "label", "score", "confidence", "aspects"]
_SUBSPLIT = re.compile(rf",|\band\b|&|{WB_L}(?:और|आणि|aur|aani){WB_R}", re.I)
_SUBJECT_FILLER = {"day", "event", "activity", "facility", "facilitie", "time"}


@dataclass
class Mention:
    aspect: str
    keyword: str
    start: int
    end: int


@dataclass
class Segment:
    text: str
    aspects: list = field(default_factory=list)  # list[(aspect, keyword)]


def compile_profile(profile: dict[str, list[str]]):
    """-> list of (aspect, keyword, compiled_regex). Skips empty keywords."""
    out = []
    for aspect, kws in profile.items():
        for kw in kws:
            kw = nfc(kw).strip().lower()
            if not kw:
                continue
            body = re.escape(kw).replace(r"\ ", r"\s+")
            if kw.isascii():
                pat = rf"{WB_L}{body}(?:s|es|ed|ing)?{WB_R}"
            else:  # Devanagari: allow a few trailing letters (Marathi case endings, plurals)
                pat = rf"{WB_L}{body}[{DEV}]{{0,4}}{WB_R}"
            out.append((aspect, kw, re.compile(pat, re.I)))
    return out


def find_mentions(text: str, compiled) -> list[Mention]:
    t = nfc(text)
    found = [Mention(a, kw, m.start(), m.end()) for a, kw, rx in compiled for m in rx.finditer(t)]
    keep = []
    for m in found:  # drop a match fully contained in a longer match of a different aspect
        dominated = any(o.aspect != m.aspect and o.start <= m.start and o.end >= m.end
                        and (o.end - o.start) > (m.end - m.start) for o in found)
        if not dominated:
            keep.append(m)
    seen, out = set(), []
    for m in sorted(keep, key=lambda x: x.start):
        if m.aspect not in seen:
            seen.add(m.aspect)
            out.append(m)
    return out


def _is_subject_only(part: str, mentions: list[Mention]) -> bool:
    kw_tokens = {normalize_token(w) for m in mentions for w in tokenize(m.keyword)}
    rest = [t for t in content_tokens(part) if t not in kw_tokens]
    return len(rest) == 0 or (len(rest) == 1 and rest[0] in _SUBJECT_FILLER)


def _split_multi(clause: str, compiled) -> list[Segment]:
    parts = [p.strip(" ,.-") for p in _SUBSPLIT.split(clause) if p and p.strip(" ,.-")]
    ments = [find_mentions(p, compiled) for p in parts]
    with_asp = [m for m in ments if m]
    distinct = {x.aspect for m in with_asp for x in m}
    if len(parts) < 2 or len(with_asp) < 2 or len(distinct) < 2:
        return [Segment(clause, [(m.aspect, m.keyword) for m in find_mentions(clause, compiled)])]
    segs, pending = [], []
    for p, ms in zip(parts, ments):
        if not ms:  # predicate-only fragment ("... and well organised") joins the previous segment
            if segs:
                segs[-1].text += " and " + p
            else:
                segs.append(Segment(p, []))
        elif _is_subject_only(p, ms):  # "Sports day and cultural events were enjoyable"
            pending += [(m.aspect, m.keyword) for m in ms]
        else:
            segs.append(Segment(p, [(m.aspect, m.keyword) for m in ms] + pending))
            pending = []
    if pending:
        segs.append(Segment(parts[-1], pending))
    for s in segs:  # de-duplicate aspects within a segment
        seen, uniq = set(), []
        for a, k in s.aspects:
            if a not in seen:
                seen.add(a)
                uniq.append((a, k))
        s.aspects = uniq
    return segs


def segment_comment(text: str, compiled) -> list[Segment]:
    out = []
    for c in clauses(text):
        out.extend(_split_multi(c, compiled))
    return out


def analyze_aspects(texts, compiled, scorer, codes=None):
    """Return (aspect_rows_df, segments_df). `scorer(list_of_segment_texts, list_of_codes) -> list[SentimentResult]`."""
    codes = codes or ["en"] * len(texts)
    per_comment = [segment_comment(t, compiled) for t in texts]
    flat, flat_codes = [], []
    for ci, segs in enumerate(per_comment):
        for s in segs:
            flat.append(s.text)
            flat_codes.append(codes[ci])
    results = scorer(flat, flat_codes) if flat else []
    rows, seg_rows, k = [], [], 0
    for ci, segs in enumerate(per_comment):
        for s in segs:
            r = results[k]
            k += 1
            seg_rows.append(dict(comment_idx=ci, segment=s.text, label=r.label, score=r.score,
                                 confidence=r.confidence, aspects="|".join(a for a, _ in s.aspects)))
            for a, kw in s.aspects:
                rows.append(dict(comment_idx=ci, aspect=a, keyword=kw, segment=s.text, label=r.label,
                                 score=r.score, confidence=r.confidence, engine=r.engine))
    return pd.DataFrame(rows, columns=ASPECT_COLS), pd.DataFrame(seg_rows, columns=SEGMENT_COLS)


def aggregate_by_comment(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (comment, aspect). Opposite opinions on the same aspect become 'Mixed' - never averaged."""
    cols = ["comment_idx", "aspect", "label", "score", "evidence", "positive_segments", "negative_segments"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for (ci, asp), g in rows.groupby(["comment_idx", "aspect"], sort=False):
        labels = list(g["label"])
        pos, neg = labels.count("Positive"), labels.count("Negative")
        if pos and neg:
            label, score = "Mixed", None
        elif pos:
            label, score = "Positive", g.loc[g.label == "Positive", "score"].mean()
        elif neg:
            label, score = "Negative", g.loc[g.label == "Negative", "score"].mean()
        elif "Neutral" in labels:
            label, score = "Neutral", g["score"].mean()
        else:
            label, score = "Unclear", None
        out.append(dict(comment_idx=ci, aspect=asp, label=label, score=score,
                        evidence=" | ".join(dict.fromkeys(g["segment"])), positive_segments=pos, negative_segments=neg))
    return pd.DataFrame(out, columns=cols)


def aspect_summary_table(agg: pd.DataFrame) -> pd.DataFrame:
    cols = ["Aspect", "Mentions", "Positive", "Negative", "Neutral", "Mixed", "% Positive", "% Negative"]
    if agg.empty:
        return pd.DataFrame(columns=cols)
    ct = pd.crosstab(agg["aspect"], agg["label"])
    for c in ("Positive", "Negative", "Neutral", "Mixed"):
        if c not in ct:
            ct[c] = 0
    ct["Mentions"] = ct.sum(axis=1)
    t = ct.reset_index().rename(columns={"aspect": "Aspect"})
    t["% Positive"] = (100 * t["Positive"] / t["Mentions"]).round(1)
    t["% Negative"] = (100 * t["Negative"] / t["Mentions"]).round(1)
    return t[cols].sort_values("Mentions", ascending=False).reset_index(drop=True)
