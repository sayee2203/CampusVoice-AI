"""Language detection (English / Hindi / Marathi / mixed / romanised) and optional translation."""
from __future__ import annotations

from .utils import tokenize, nfc

LABELS = {"en": "English", "hi": "Hindi", "mr": "Marathi", "mixed": "Mixed (Devanagari + English)",
          "romanized": "Romanised Hindi/Marathi (Hinglish)", "other": "Other", "unknown": "Unknown"}
NON_ENGLISH = {"hi", "mr", "mixed", "romanized", "other"}

_MR = {nfc(w) for w in "आहे आहेत नाही आणि पण मला खूप होते होती आमच्या तर मध्ये साठी झाल्या छान".split()}
_HI = {nfc(w) for w in "है हैं नहीं और लेकिन बहुत था थी में को का की के हम मुझे बहुत हूँ हूं".split()}
HINGLISH = set("""hai hain nahi nahin bahut bahot accha achha acha achhe acche kharab bekar aur lekin magar ka ki ke mein mai
hum humare khana padhai padhate padhata badhiya bura buri kaafi thoda bhi toh koi kuch raha rahi rahe hota hoti hote zyada jyada
sahi galat mujhe humein ahe ahet khup aani mala chan chaan changla changle vait safai mast""".split())

_GIVEN = {"en": "en", "english": "en", "eng": "en", "hi": "hi", "hindi": "hi", "mr": "mr", "marathi": "mr",
          "hinglish": "romanized", "mixed": "mixed"}


def _langdetect(text: str, min_conf: float = 0.0):
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0
        best = detect_langs(text)[0]
        return (best.lang, best.prob) if best.prob >= min_conf else (None, 0.0)
    except Exception:
        return (None, 0.0)


def normalize_given(value):
    if value is None:
        return None
    return _GIVEN.get(str(value).strip().lower())


def detect_language(text, given=None) -> str:
    """Return a code: en, hi, mr, mixed, romanized, other, unknown. A valid user-supplied value wins."""
    g = normalize_given(given)
    if g:
        return g
    t = nfc(text)
    letters = [c for c in t if c.isalpha()]
    if len(letters) < 3:
        return "unknown"
    ratio = sum(1 for c in letters if "\u0900" <= c <= "\u097F") / len(letters)
    toks = tokenize(t)
    if ratio >= 0.6:
        mr = sum(1 for w in toks if w in _MR)
        hi = sum(1 for w in toks if w in _HI)
        if mr != hi:
            return "mr" if mr > hi else "hi"
        lang, _ = _langdetect(t)
        return "mr" if lang == "mr" else "hi"
    if ratio >= 0.1:
        return "mixed"
    hits = sum(1 for w in toks if w in HINGLISH)
    if toks and hits >= 2 and hits / len(toks) >= 0.2:
        return "romanized"
    if len(toks) >= 5:
        lang, conf = _langdetect(t, 0.9)
        if lang in ("hi", "mr"):
            return "romanized"
        if lang and lang != "en":
            return "other"
    return "en"


def label(code: str) -> str:
    return LABELS.get(code, "Other")


_CACHE: dict[str, str] = {}


def translate_to_english(texts, codes, max_items: int = 400):
    """Optional machine translation (needs `deep-translator` + internet).

    Returns (list of translation-or-None, status message). Only non-English comments are translated.
    Translations are machine generated and always shown separately from the original text.
    """
    out = [None] * len(texts)
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        return out, "Translation unavailable: install `deep-translator` (pip install deep-translator)."
    tr = GoogleTranslator(source="auto", target="en")
    done = 0
    for i, (t, c) in enumerate(zip(texts, codes)):
        if c not in NON_ENGLISH or not str(t).strip():
            continue
        if t in _CACHE:
            out[i] = _CACHE[t]
            continue
        if done >= max_items:
            return out, f"Translated the first {max_items} non-English comments only."
        try:
            out[i] = _CACHE[t] = tr.translate(str(t)[:4500])
            done += 1
        except Exception as e:  # offline, rate-limited, etc.
            return out, f"Translation stopped ({type(e).__name__}): check your internet connection."
    return out, "ok"
