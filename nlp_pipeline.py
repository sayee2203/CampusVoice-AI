"""CampusVoice AI - core NLP pipeline (Assignments 2-10)."""
import re
import math
from collections import Counter, defaultdict

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.util import ngrams
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

for _r in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4",
           "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(_r, quiet=True)

STOP = set(stopwords.words("english")) | {"college", "get", "also", "would", "could"}
STEM = PorterStemmer()
LEMM = WordNetLemmatizer()
VADER = SentimentIntensityAnalyzer()

# Domain lexicon: words VADER does not score correctly for campus feedback (scale -4 to +4)
VADER.lexicon.update({
    "slow": -2.0, "slower": -2.0, "outdated": -2.2, "irregular": -1.8, "disconnecting": -2.0,
    "disconnect": -1.8, "disconnected": -1.8, "lag": -1.5, "laggy": -2.0, "crowded": -1.5,
    "dirty": -2.3, "unclean": -2.0, "unhygienic": -2.3, "expensive": -1.8, "overpriced": -2.0,
    "late": -1.5, "delay": -1.5, "delayed": -1.8, "mess": -2.0, "waste": -2.0, "lacking": -1.8,
    "limited": -1.2, "few": -1.0, "unavailable": -1.5, "stressful": -2.0,
    "useful": 2.0, "organized": 1.5, "informative": 1.8, "enjoyable": 2.0, "inspiring": 2.0,
})

# ---------- Aspect lexicon (edit to match your college) ----------
ASPECTS = {
    "Teaching": ["faculty", "teacher", "teaching", "professor", "lecture", "explain",
                 "syllabus", "exam", "notes", "tutorial"],
    "Laboratory & Infrastructure": ["lab", "laboratory", "computer", "system", "internet",
                                    "wifi", "wi-fi", "network", "classroom", "projector",
                                    "equipment", "library", "building", "hostel", "laboratories", "classroom"],
    "Placements": ["placement", "placements", "company", "companies", "recruit", "recruitment", "internship",
                   "package", "interview", "job", "career"],
    "Events": ["event", "fest", "workshop", "seminar", "competition", "club", "hackathon"],
    "Canteen & Campus Services": ["canteen", "food", "mess", "parking", "transport", "bus",
                                  "fees", "fee", "office", "water", "washroom"],
}

# ---------- Emotion lexicon (simple baseline; swap for a pretrained model) ----------
EMOTIONS = {
    "Joy": ["excellent", "great", "love", "happy", "helpful", "amazing", "wonderful", "enjoy",
            "enjoyed", "enjoyable", "clear", "supportive", "good", "inspiring", "useful", "polite"],
    "Frustration": ["slow", "waiting", "frustrating", "disconnecting", "keeps", "poor", "broken",
                    "delay", "irritating", "expensive", "useless", "outdated", "irregular", "late",
                    "mess", "waste", "stressful", "dirty", "crowded", "unclean", "rush", "rushed"],
    "Anger": ["terrible", "worst", "unacceptable", "angry", "rude", "disgusting", "ridiculous"],
    "Sadness": ["disappointed", "sad", "unhappy", "upset", "miss", "lonely"],
    "Worry": ["worried", "concern", "concerned", "afraid", "anxious", "hope", "fear", "uncertain"],
}
# On ties, problems rank above praise so management sees them
EMOTION_PRIORITY = ["Anger", "Frustration", "Sadness", "Worry", "Joy"]

# ---------- Custom entities for NER (Assignment 5) ----------
CUSTOM_ENTITIES = [
    ("Computer Lab", "FACILITY"), ("Library", "FACILITY"), ("Canteen", "FACILITY"),
    ("Placement Cell", "ORG"), ("Training and Placement Cell", "ORG"),
    ("Computer Science", "DEPARTMENT"), ("Mechanical", "DEPARTMENT"), ("Electronics", "DEPARTMENT"),
]
_nlp = None


def get_spacy():
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm")
        except (ImportError, OSError):
            return None
        ruler = _nlp.add_pipe("entity_ruler", before="ner")
        ruler.add_patterns([{"label": lbl, "pattern": [{"LOWER": w.lower()} for w in txt.split()]}
                            for txt, lbl in CUSTOM_ENTITIES])
    return _nlp


# ---------- Assignments 2-3: cleaning, language, tokens, stem, lemma ----------
def clean_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"http\S+|[^a-z0-9\s'.,!?-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def detect_language(t: str) -> str:
    try:
        from langdetect import detect
        return detect(t)
    except Exception:
        return "unknown"


def content_tokens(t: str):
    return [w for w in word_tokenize(clean_text(t)) if w.isalpha() and w not in STOP and len(w) > 2]


def lemmas(t: str):
    return [LEMM.lemmatize(w) for w in content_tokens(t)]


def stems(t: str):
    return [STEM.stem(w) for w in content_tokens(t)]


# ---------- Assignment 4/5: POS and NER ----------
def pos_tags(t: str):
    return nltk.pos_tag(word_tokenize(str(t)))


def entities(t: str):
    nlp = get_spacy()
    if nlp is None:  # fallback: match the custom college entity list only
        return [(txt, lbl) for txt, lbl in CUSTOM_ENTITIES
                if re.search(rf"\b{re.escape(txt)}\b", str(t), flags=re.I)]
    return [(e.text, e.label_) for e in nlp(str(t)).ents]


# ---------- Assignment 6: TF-IDF keywords ----------
def tfidf_keywords(texts, top_k=3):
    cleaned = [" ".join(lemmas(t)) for t in texts]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(cleaned)
    terms = vec.get_feature_names_out()
    out = []
    for i in range(X.shape[0]):
        row = X[i].toarray().ravel()
        idx = row.argsort()[::-1][:top_k]
        out.append(", ".join(terms[j] for j in idx if row[j] > 0))
    return out


# ---------- Assignment 7: n-grams ----------
def frequent_phrases(texts, n=2, top=15):
    c = Counter()
    for t in texts:
        c.update(" ".join(g) for g in ngrams(lemmas(t), n))
    return c.most_common(top)


# ---------- Assignment 8: bigram sequence probability (add-one smoothing) ----------
class BigramModel:
    def __init__(self, texts):
        self.uni, self.bi = Counter(), Counter()
        for t in texts:
            for s in sent_tokenize(clean_text(t)):
                w = ["<s>"] + word_tokenize(s) + ["</s>"]
                self.uni.update(w)
                self.bi.update(zip(w, w[1:]))
        self.V = len(self.uni)

    def log_prob(self, sentence):
        w = ["<s>"] + word_tokenize(clean_text(sentence)) + ["</s>"]
        lp = 0.0
        for a, b in zip(w, w[1:]):
            lp += math.log((self.bi[(a, b)] + 1) / (self.uni[a] + self.V))
        return lp


# ---------- Assignment 9: LDA ----------
def run_lda(texts, num_topics=5, passes=10):
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer
    docs = [" ".join(lemmas(t)) for t in texts]
    cv = CountVectorizer(min_df=1, max_df=0.8)
    X = cv.fit_transform(docs)
    lda = LatentDirichletAllocation(n_components=num_topics, max_iter=passes * 2, random_state=42)
    doc_topic = lda.fit_transform(X)
    terms = cv.get_feature_names_out()
    topics = {i: ", ".join(terms[j] for j in comp.argsort()[::-1][:6])
              for i, comp in enumerate(lda.components_)}
    return topics, doc_topic.argmax(axis=1).tolist()


# ---------- Assignment 10: sentiment, emotion, aspect-based opinion mining ----------
def label_from_score(s):
    return "Positive" if s >= 0.05 else "Negative" if s <= -0.05 else "Neutral"


def clauses(text):
    """Split into sentences, then on 'but/however' so praise and complaints separate."""
    out = []
    for s in sent_tokenize(str(text)):
        out.extend(p.strip() for p in re.split(r"\bbut\b|\bhowever\b|\balthough\b", s, flags=re.I) if p.strip())
    return out


def aspect_sentiment(text):
    """Return {aspect: compound score} using clause-level VADER."""
    scores = defaultdict(list)
    for c in clauses(text):
        low = c.lower()
        for asp, kws in ASPECTS.items():
            if any(re.search(rf"\b{re.escape(k)}(s|es|ed|ing)?\b", low) for k in kws):
                scores[asp].append(VADER.polarity_scores(c)["compound"])
    return {a: sum(v) / len(v) for a, v in scores.items()}


def overall_sentiment(text):
    cl = [VADER.polarity_scores(c)["compound"] for c in clauses(text)] or [0]
    if max(cl) >= 0.2 and min(cl) <= -0.2:
        return "Mixed"
    return label_from_score(VADER.polarity_scores(str(text))["compound"])


def _emotion_scores(text):
    toks = set(word_tokenize(clean_text(text)))
    toks |= {LEMM.lemmatize(w) for w in toks}
    return {e: len(toks & set(ws)) for e, ws in EMOTIONS.items()}


def detect_emotion(text):
    """Main emotion; ties go to the problem emotion (see EMOTION_PRIORITY)."""
    sc = _emotion_scores(text)
    best = max(sc, key=lambda e: (sc[e], -EMOTION_PRIORITY.index(e)))
    return best if sc[best] > 0 else "Neutral"


def all_emotions(text):
    """Every emotion found, e.g. 'Worry + Joy' for a mixed comment."""
    sc = _emotion_scores(text)
    found = sorted((e for e in sc if sc[e] > 0), key=lambda e: (-sc[e], EMOTION_PRIORITY.index(e)))
    return " + ".join(found) if found else "Neutral"


def hf_emotion_pipeline():
    """Optional upgrade: pretrained emotion model (needs transformers + torch)."""
    from transformers import pipeline
    return pipeline("text-classification",
                    model="j-hartmann/emotion-english-distilroberta-base", top_k=1)


# ---------- Recommendations ----------
def recommendations(df, min_mentions=2):
    """df must have an 'aspects' column of dicts. Evidence-based suggestions."""
    rows = []
    for asp in ASPECTS:
        vals = [d[asp] for d in df["aspects"] if asp in d]
        if len(vals) < min_mentions:
            continue
        neg = sum(v <= -0.05 for v in vals)
        rows.append({"Aspect": asp, "Mentions": len(vals), "Negative %": round(100 * neg / len(vals), 1),
                     "Avg score": round(sum(vals) / len(vals), 2)})
    rec = pd.DataFrame(rows).sort_values("Negative %", ascending=False) if rows else pd.DataFrame()
    if not rec.empty:
        rec["Suggested action"] = rec.apply(
            lambda r: f"Review {r['Aspect'].lower()} - {r['Negative %']}% of {r['Mentions']} mentions are negative"
            if r["Negative %"] >= 40 else "Maintain current performance", axis=1)
    return rec


# ---------- Full pipeline ----------
def analyze(df: pd.DataFrame, text_col="feedback", num_topics=4) -> pd.DataFrame:
    df = df.copy()
    texts = df[text_col].astype(str).tolist()
    df["language"] = [detect_language(t) for t in texts]
    df["word_count"] = [len(word_tokenize(t)) for t in texts]
    df["sentence_count"] = [len(sent_tokenize(t)) for t in texts]
    df["lemmas"] = [" ".join(lemmas(t)) for t in texts]
    df["keywords"] = tfidf_keywords(texts)
    df["entities"] = [entities(t) for t in texts]
    df["sentiment"] = [overall_sentiment(t) for t in texts]
    df["emotion"] = [detect_emotion(t) for t in texts]
    df["all_emotions"] = [all_emotions(t) for t in texts]
    df["aspects"] = [aspect_sentiment(t) for t in texts]
    bm = BigramModel(texts)
    df["log_prob"] = [round(bm.log_prob(t), 2) for t in texts]
    if len(texts) >= 8:
        topics, dom = run_lda(texts, num_topics=min(num_topics, len(texts) // 2))
        df["lda_topic"] = [topics.get(d, "n/a") for d in dom]
    else:
        df["lda_topic"] = "n/a (need 8+ comments)"
    return df
