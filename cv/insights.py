"""Evidence-based trend and insight helpers (pure pandas). Every sentence is built from the analysed data."""
from __future__ import annotations

import pandas as pd

from .kpis import compute_kpis, fmt_pct, satisfaction_label


def pick_freq(dates: pd.Series) -> str:
    d = dates.dropna()
    if d.empty:
        return "W"
    return "MS" if (d.max() - d.min()).days >= 75 else "W"


def period_kpis(df: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    cols = ["period", "responses", "classified", "satisfaction", "pct_positive", "pct_negative"]
    if df is None or "date" not in df.columns or df["date"].dropna().empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for period, g in df.dropna(subset=["date"]).groupby(pd.Grouper(key="date", freq=freq)):
        if len(g) == 0:
            continue
        k = compute_kpis(g)
        rows.append([period, k["total"], k["classified"], k["satisfaction"], k["pct_positive"], k["pct_negative"]])
    return pd.DataFrame(rows, columns=cols)


def aspect_period_matrix(agg: pd.DataFrame, comments: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    """% negative mentions per aspect per period (rows: aspect, columns: period). Empty if no dates."""
    if agg is None or agg.empty or "date" not in comments.columns or comments["date"].dropna().empty:
        return pd.DataFrame()
    m = agg.merge(comments[["comment_idx", "date"]], on="comment_idx").dropna(subset=["date"])
    if m.empty:
        return pd.DataFrame()
    m["period"] = m["date"].dt.to_period("M" if freq.startswith("M") else "W").dt.start_time
    m["neg"] = (m["label"] == "Negative").astype(float)
    piv = m.pivot_table(index="aspect", columns="period", values="neg", aggfunc="mean") * 100
    return piv.round(1)


def _aspect_table(agg: pd.DataFrame) -> pd.DataFrame:
    if agg is None or agg.empty:
        return pd.DataFrame(columns=["aspect", "mentions", "positive", "negative"])
    g = agg.groupby("aspect")["label"]
    t = pd.DataFrame({"mentions": g.size(), "positive": g.apply(lambda s: (s == "Positive").sum()),
                      "negative": g.apply(lambda s: (s == "Negative").sum())}).reset_index()
    return t


def generate_insights(comments: pd.DataFrame, agg: pd.DataFrame, min_mentions: int = 3) -> list[str]:
    """Plain-language findings. Small samples are flagged; nothing is invented."""
    k = compute_kpis(comments)
    if not k["classified"]:
        return ["There are no classified responses in the current selection, so no insights can be generated."]
    out = [f"{k['total']:,} responses analysed: {fmt_pct(k['pct_positive'])} positive, {fmt_pct(k['pct_negative'])} negative. "
           f"Overall satisfaction is {k['satisfaction']:.1f}/100 ({satisfaction_label(k['satisfaction']).lower()})."]
    t = _aspect_table(agg)
    t = t[t["mentions"] >= min_mentions]
    if len(t):
        worst = t.sort_values(["negative", "mentions"], ascending=False).iloc[0]
        if worst["negative"] > 0:
            out.append(f"Most criticised area: {worst['aspect']} - {int(worst['negative'])} of {int(worst['mentions'])} mentions "
                       f"({100 * worst['negative'] / worst['mentions']:.0f}%) were negative.")
        best = t.sort_values(["positive", "mentions"], ascending=False).iloc[0]
        if best["positive"] > 0:
            out.append(f"Most praised area: {best['aspect']} - {int(best['positive'])} of {int(best['mentions'])} mentions "
                       f"({100 * best['positive'] / best['mentions']:.0f}%) were positive.")
    else:
        out.append(f"No aspect has {min_mentions}+ mentions yet, so aspect-level comparisons are not reliable.")
    if "date" in comments.columns and comments["date"].notna().any():
        freq = pick_freq(comments["date"])
        p = period_kpis(comments, freq)
        p = p[p["classified"] >= 5]
        if len(p) >= 2:
            a, b = p.iloc[0], p.iloc[-1]
            fmt = "%b %Y" if freq == "MS" else "week of %d %b"
            diff = b["satisfaction"] - a["satisfaction"]
            word = "rose" if diff > 2 else "fell" if diff < -2 else "stayed roughly flat"
            out.append(f"Satisfaction {word}: {a['satisfaction']:.1f} ({a['period']:{fmt}}, {int(a['classified'])} responses) -> "
                       f"{b['satisfaction']:.1f} ({b['period']:{fmt}}, {int(b['classified'])} responses).")
        else:
            out.append("Not enough dated responses per period (5+ needed in at least two periods) to describe a trend.")
    if "emotion" in comments.columns and len(comments):
        top = comments["emotion"].value_counts()
        out.append(f"Most common emotion: {top.index[0]} ({100 * top.iloc[0] / len(comments):.0f}% of responses).")
    if k["total"] < 30:
        out.append("Caution: fewer than 30 responses - treat percentages and trends as indicative only.")
    return out
