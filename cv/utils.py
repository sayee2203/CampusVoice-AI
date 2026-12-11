"""Shared helpers: caching, Unicode-aware tokenisation, stop-words, clause splitting."""
from __future__ import annotations

import functools
import re
import unicodedata

DEV = "\u0900-\u0963\u0966-\u097F"  # Devanagari letters/marks, without the danda
WORD_RE = re.compile(rf"[A-Za-z0-9{DEV}][A-Za-z0-9{DEV}'\-]*")
WB_L = rf"(?<![A-Za-z0-9_{DEV}])"   # word boundaries that understand Devanagari
WB_R = rf"(?![A-Za-z0-9_{DEV}])"

STOP_EN = set("""a an the and or but if so of to in on at by for with from as is are was were be been being am
i me my we our you your he she it its they them their this that these those there here have has had do does did
not no nor too very can could would should will just than then also get got into out up down over under again
college campus please really much many more most some any all each every one two about after before while when
what which who whom how why where""".split())
STOP_HI_MR = set("""है हैं था थी थे और का की के में से को पर यह वह भी तो ही कि एक हम मैं बहुत नहीं लेकिन हो रहा रही रहे कर करते
करता जाता आहे आहेत होते होती आणि पण हे ते या त्या मी आम्ही खूप नाही साठी मध्ये ला चा ची चे तर पासून वर hai hain aur ka ki ke
nahi nahin bahut ahe ahet khup aani""".split())
STOP = STOP_EN | STOP_HI_MR


def nfc(s: str) -> str:
    """Unicode NFC so that nukta/matra variants compare equal."""
    return unicodedata.normalize("NFC", str(s or ""))


def cache_resource(fn):
    """Streamlit's cache_resource when available, otherwise lru_cache (keeps tests importable)."""
    try:
        import streamlit as st
        return st.cache_resource(show_spinner=False)(fn)
    except Exception:  # streamlit not installed
        return functools.lru_cache(maxsize=None)(fn)


def tokenize(text) -> list[str]:
    return WORD_RE.findall(nfc(text).lower())


def normalize_token(tok: str) -> str:
    if tok.endswith("'s"):
        tok = tok[:-2]
    if tok.isascii() and len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        tok = tok[:-1]
    return tok


def content_tokens(text, extra_stop=()) -> list[str]:
    out = []
    for t in tokenize(text):
        t = normalize_token(t)
        if t in STOP or t in extra_stop or t.isdigit():
            continue
        if (t.isascii() and len(t) < 3) or len(t) < 2:
            continue
        out.append(t)
    return out


SENT_RE = re.compile(r"(?<=[.!?\u0964])\s+|\n+")
_CONTRAST = ["but", "however", "although", "though", "whereas", "लेकिन", "परंतु", "मगर", "किंतु", "पण",
             "परंतू", "lekin", "magar", "parantu", "kintu"]
CONTRAST_RE = re.compile(rf"{WB_L}(?:{'|'.join(re.escape(nfc(w)) for w in _CONTRAST)}){WB_R}|;", re.I)
_STRIP = " ,.-\u2013\u2014:!?\u0964\"'()"


def split_sentences(text) -> list[str]:
    return [p.strip() for p in SENT_RE.split(nfc(text).strip()) if p and p.strip()]


def clauses(text) -> list[str]:
    """Sentences, then split on contrast words (but/however/लेकिन/पण...) so praise and complaints separate."""
    out = []
    for s in split_sentences(text):
        for c in CONTRAST_RE.split(s):
            c = (c or "").strip(_STRIP)
            if c:
                out.append(c)
    return out
