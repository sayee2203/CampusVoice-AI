"""KPI maths (pure pandas, no Streamlit) so the numbers are testable and documented in one place.

Definitions
-----------
* Total feedback   = rows with non-empty feedback text.
* Classified       = rows whose sentiment is Positive, Neutral, Negative or Mixed.
                     Missing / 'Unclear' / unknown labels are excluded from every sentiment-specific number.
* Positive %       = positive / classified x 100 (same for Negative, Neutral, Mixed).
* Overall satisfaction (0-100) = 100 x (Positive x 1 + Mixed x 0.5 + Neutral x 0.5 + Negative x 0) / classified.
  So 100 = everyone positive, 50 = everything neutral/mixed (or an even positive/negative split), 0 = everyone negative.
"""
from __future__ import annotations

import pandas as pd

VALID = ("Positive", "Neutral", "Negative", "Mixed")
SAT_WEIGHTS = {"Positive": 1.0, "Mixed": 0.5, "Neutral": 0.5, "Negative": 0.0}
SAT_FORMULA = "Satisfaction = 100 x (Positive + 0.5 x Neutral + 0.5 x Mixed) / classified responses"


def _pct(n: int, d: int):
    return 100.0 * n / d if d else None


def compute_kpis(df) -> dict:
    """Never raises: handles None, empty frames and a missing 'sentiment' / 'feedback' column."""
    k = dict(total=0, classified=0, unclassified=0, positive=0, negative=0, neutral=0, mixed=0,
             pct_positive=None, pct_negative=None, pct_neutral=None, pct_mixed=None, satisfaction=None)
    if df is None or len(df) == 0:
        return k
    if "feedback" in df.columns:
        k["total"] = int(df["feedback"].fillna("").astype(str).str.strip().ne("").sum())
    else:
        k["total"] = int(len(df))
    if "sentiment" not in df.columns:
        k["unclassified"] = k["total"]
        return k
    s = df["sentiment"].where(df["sentiment"].isin(VALID))
    counts = s.value_counts()
    k["classified"] = int(s.notna().sum())
    k["unclassified"] = int(len(df) - k["classified"])
    for lab in VALID:
        k[lab.lower()] = int(counts.get(lab, 0))
        k["pct_" + lab.lower()] = _pct(k[lab.lower()], k["classified"])
    if k["classified"]:
        k["satisfaction"] = 100.0 * sum(SAT_WEIGHTS[l] * k[l.lower()] for l in VALID) / k["classified"]
    return k


def fmt_pct(x, digits: int = 1) -> str:
    return "-" if x is None or pd.isna(x) else f"{x:.{digits}f}%"


def fmt_int(n) -> str:
    return "0" if n is None or pd.isna(n) else f"{int(n):,}"


def satisfaction_label(score) -> str:
    if score is None or pd.isna(score):
        return "No classified responses"
    return "Strong" if score >= 75 else "Good" if score >= 60 else "Fair" if score >= 45 else "Needs attention"
