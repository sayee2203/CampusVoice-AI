"""Plotly figures for the dashboard (plotly is imported lazily so the core stays testable without it)."""
from __future__ import annotations

import pandas as pd

from .theme import SENTIMENT_COLORS as COLORS, plotly_layout
ORDER = ["Positive", "Neutral", "Negative", "Mixed", "Unclear"]
FREQ = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}


def _px():
    import plotly.express as px
    return px


def _style(fig, height=340):
    fig.update_layout(**plotly_layout(height))
    return fig


def sentiment_donut(df: pd.DataFrame, col: str = "sentiment", title="Sentiment distribution"):
    c = df[col].value_counts().reindex(ORDER).dropna().reset_index()
    c.columns = ["label", "count"]
    fig = _px().pie(c, names="label", values="count", hole=0.55, color="label", color_discrete_map=COLORS, title=title)
    fig.update_traces(textinfo="percent+label")
    return _style(fig)


def emotion_bar(df: pd.DataFrame, title="Emotion distribution"):
    c = df["emotion"].value_counts().reset_index()
    c.columns = ["emotion", "count"]
    fig = _px().bar(c, x="emotion", y="count", color="emotion", title=title, text="count")
    fig.update_layout(showlegend=False)
    return _style(fig)


def emotion_mean_scores(scores: list, title="Average model probability per emotion"):
    rows = [s for s in scores if s]
    if not rows:
        return None
    m = pd.DataFrame(rows).fillna(0).mean().sort_values(ascending=False).reset_index()
    m.columns = ["emotion", "mean probability"]
    fig = _px().bar(m, x="emotion", y="mean probability", title=title, color="emotion")
    fig.update_layout(showlegend=False)
    return _style(fig)


def trend_chart(df: pd.DataFrame, freq: str = "W", mode: str = "counts"):
    d = df.dropna(subset=["date"])
    if d.empty:
        return None
    if mode == "avg":
        g = d.groupby(pd.Grouper(key="date", freq=freq))["sentiment_score"].mean().reset_index()
        fig = _px().line(g, x="date", y="sentiment_score", markers=True, title="Average sentiment score over time")
        fig.add_hline(y=0, line_dash="dot", line_color="#999")
        return _style(fig)
    g = d.groupby([pd.Grouper(key="date", freq=freq), "sentiment"]).size().reset_index(name="count")
    fig = _px().line(g, x="date", y="count", color="sentiment", markers=True, color_discrete_map=COLORS,
                     title="Feedback volume by sentiment over time")
    return _style(fig)


def aspect_stacked(agg: pd.DataFrame, pct: bool = False):
    if agg.empty:
        return None
    ct = pd.crosstab(agg["aspect"], agg["label"])
    ct = ct.reindex(columns=[c for c in ORDER if c in ct.columns])
    ct = ct.loc[ct.sum(axis=1).sort_values().index]
    if pct:
        ct = ct.div(ct.sum(axis=1), axis=0) * 100
    long = ct.reset_index().melt(id_vars="aspect", var_name="label", value_name="value")
    fig = _px().bar(long, y="aspect", x="value", color="label", orientation="h", color_discrete_map=COLORS,
                    title="Sentiment per aspect" + (" (%)" if pct else " (mentions)"))
    fig.update_layout(xaxis_title="% of mentions" if pct else "mentions", yaxis_title="")
    return _style(fig, max(320, 40 * len(ct) + 120))


def aspect_top_bar(agg: pd.DataFrame, label: str, top: int = 8):
    s = agg[agg["label"] == label]["aspect"].value_counts().head(top).iloc[::-1]
    if s.empty:
        return None
    d = s.reset_index()
    d.columns = ["aspect", "mentions"]
    fig = _px().bar(d, y="aspect", x="mentions", orientation="h", title=f"Most discussed {label.lower()} aspects",
                    color_discrete_sequence=[COLORS[label]])
    fig.update_layout(yaxis_title="")
    return _style(fig, max(260, 36 * len(d) + 110))


def language_bar(df: pd.DataFrame):
    c = df["language"].value_counts().reset_index()
    c.columns = ["language", "count"]
    fig = _px().bar(c, x="language", y="count", color="language", title="Comments per language", text="count")
    fig.update_layout(showlegend=False)
    return _style(fig)


def language_sentiment(df: pd.DataFrame):
    ct = pd.crosstab(df["language"], df["sentiment"])
    ct = ct.reindex(columns=[c for c in ORDER if c in ct.columns])
    long = ct.reset_index().melt(id_vars="language", var_name="sentiment", value_name="count")
    fig = _px().bar(long, x="language", y="count", color="sentiment", color_discrete_map=COLORS,
                    title="Sentiment by language", barmode="stack")
    return _style(fig)


def confusion_heatmap(ct: pd.DataFrame, title="VADER vs transformer"):
    fig = _px().imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Blues", title=title)
    fig.update_layout(xaxis_title="Transformer", yaxis_title="VADER")
    return _style(fig)


def embedding_scatter(coords: pd.DataFrame, title="Word embeddings (2-D projection)"):
    fig = _px().scatter(coords, x="x", y="y", text="word", title=title)
    fig.update_traces(textposition="top center", marker=dict(size=7))
    return _style(fig, 520)


def satisfaction_trend(p: pd.DataFrame):
    """Overall satisfaction (0-100) per period from insights.period_kpis."""
    if p is None or p.empty or p["satisfaction"].dropna().empty:
        return None
    fig = _px().line(p, x="period", y="satisfaction", markers=True, title="Overall satisfaction over time (0-100)",
                     hover_data={"responses": True, "classified": True})
    fig.add_hline(y=50, line_dash="dot", line_color="#94A3B8", annotation_text="neutral (50)")
    fig.update_yaxes(range=[0, 100])
    return _style(fig)


def aspect_heatmap(matrix: pd.DataFrame):
    """% negative mentions per aspect and period."""
    if matrix is None or matrix.empty:
        return None
    m = matrix.copy()
    m.columns = [c.strftime("%d %b %Y") for c in m.columns]
    fig = _px().imshow(m, text_auto=".0f", aspect="auto", color_continuous_scale=["#FFFFFF", "#F6B8B3", "#E0534A"],
                       title="% negative mentions per aspect and period", zmin=0, zmax=100)
    fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="")
    return _style(fig, max(300, 34 * len(m) + 120))
