"""PDF / Word / Excel / CSV report generation. All numbers come from the (filtered) analysed data."""
from __future__ import annotations

import io
import os
import time
from xml.sax.saxutils import escape

import pandas as pd

from .topics import complaints_and_praise
from .aspects import aspect_summary_table

FOCUS = ("hostel", "sport", "teach")  # aspects that get their own section when present
SENT_ORDER = ["Positive", "Neutral", "Negative", "Mixed", "Unclear"]
PALETTE = {"Positive": "#2E7D32", "Negative": "#C62828", "Neutral": "#78909C", "Mixed": "#F9A825", "Unclear": "#CFD8DC"}


def safe_cell(v):
    """Prevent spreadsheet formula injection when exporting user text."""
    return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v


def build_summary(comments: pd.DataFrame, agg: pd.DataFrame, filters_desc: str = "No filters applied",
                  title: str = "CampusVoice AI - Feedback Analysis Report", profile: str = "") -> dict:
    n = len(comments)
    counts = comments["sentiment"].value_counts().to_dict() if n else {}
    pct = {k: round(100 * v / n, 1) for k, v in counts.items()} if n else {}
    table = aspect_summary_table(agg)
    complaints, praise = complaints_and_praise(agg)
    dates = comments["date"].dropna() if "date" in comments else pd.Series(dtype="datetime64[ns]")
    date_range = f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}" if len(dates) else "No date column in this dataset"
    focus = {}
    for _, r in table.iterrows():
        if any(k in r["Aspect"].lower() for k in FOCUS):
            g = agg[agg["aspect"] == r["Aspect"]]
            ex = lambda lab: [e[:160] for e in g[g.label == lab]["evidence"].head(2)]
            focus[r["Aspect"]] = {"row": r.to_dict(), "positive_examples": ex("Positive"), "negative_examples": ex("Negative")}
    recs = []
    for _, r in table.iterrows():
        if r["Mentions"] >= 2 and r["% Negative"] >= 40:
            g = agg[(agg.aspect == r["Aspect"]) & (agg.label == "Negative")]
            ex = g["evidence"].iloc[0][:120] if len(g) else ""
            recs.append(f"Review {r['Aspect']}: {int(r['Negative'])} of {int(r['Mentions'])} mentions "
                        f"({r['% Negative']:.0f}%) were negative. Example: \u201c{ex}\u201d")
    keep = [f"{r['Aspect']} ({r['% Positive']:.0f}% positive across {int(r['Mentions'])} mentions)"
            for _, r in table.iterrows() if r["Mentions"] >= 2 and r["% Positive"] >= 60]
    if not recs:
        recs.append("No aspect had 2+ mentions with at least 40% negative feedback, so no specific action is triggered.")
    conclusion = (f"{n} comments were analysed" + (f"; {pct.get('Positive', 0)}% positive, {pct.get('Negative', 0)}% negative, "
                  f"{pct.get('Mixed', 0)}% mixed and {pct.get('Neutral', 0)}% neutral." if n else "."))
    if len(table):
        top = table.iloc[0]
        conclusion += f" The most discussed aspect was {top['Aspect']} ({int(top['Mentions'])} mentions)."
        worst = table[table["Mentions"] >= 2].sort_values("% Negative", ascending=False)
        if len(worst) and worst.iloc[0]["% Negative"] > 0:
            conclusion += f" The highest share of negative feedback was for {worst.iloc[0]['Aspect']} ({worst.iloc[0]['% Negative']:.0f}%)."
    if n < 30:
        conclusion += " Note: fewer than 30 comments - treat percentages as indicative only."
    scores = comments["sentiment_score"].dropna() if "sentiment_score" in comments else []
    return {
        "title": title, "generated": time.strftime("%Y-%m-%d %H:%M"), "profile": profile, "filters": filters_desc,
        "date_range": date_range, "total": n, "counts": counts, "pct": pct,
        "avg_score": round(float(scores.mean()), 3) if len(scores) else None,
        "emotions": comments["emotion"].value_counts().to_dict() if n else {},
        "languages": comments["language"].value_counts().to_dict() if n and "language" in comments else {},
        "aspect_table": table, "complaints": complaints, "praise": praise, "focus": focus,
        "recommendations": recs, "maintain": keep, "conclusion": conclusion,
    }


# ---------------- charts (matplotlib, so no browser/kaleido needed) ----------------
def chart_images(s: dict, comments: pd.DataFrame, agg: pd.DataFrame) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imgs = {}

    def png(fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()

    if s["counts"]:
        labs = [l for l in SENT_ORDER if l in s["counts"]]
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.pie([s["counts"][l] for l in labs], labels=labs, colors=[PALETTE[l] for l in labs], autopct="%1.0f%%",
               wedgeprops=dict(width=0.45))
        ax.set_title("Sentiment distribution")
        imgs["sentiment"] = png(fig)
    if s["emotions"]:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.bar(list(s["emotions"]), list(s["emotions"].values()), color="#5C6BC0")
        ax.set_title("Emotion distribution")
        ax.set_ylabel("comments")
        plt.xticks(rotation=30, ha="right")
        imgs["emotion"] = png(fig)
    t = s["aspect_table"]
    if len(t):
        d = t.sort_values("Mentions").tail(12)
        fig, ax = plt.subplots(figsize=(6.2, max(2.6, 0.38 * len(d) + 1)))
        left = [0] * len(d)
        for lab in ("Positive", "Neutral", "Negative", "Mixed"):
            ax.barh(d["Aspect"], d[lab], left=left, color=PALETTE[lab], label=lab)
            left = [a + b for a, b in zip(left, d[lab])]
        ax.set_title("Sentiment per aspect (mentions)")
        ax.legend(fontsize=7, loc="lower right")
        imgs["aspects"] = png(fig)
    if "date" in comments and comments["date"].notna().any():
        d = comments.dropna(subset=["date"]).groupby([pd.Grouper(key="date", freq="W"), "sentiment"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(6.2, 3))
        for lab in [l for l in SENT_ORDER if l in d.columns]:
            ax.plot(d.index, d[lab], marker="o", color=PALETTE[lab], label=lab)
        ax.set_title("Weekly feedback volume by sentiment")
        ax.legend(fontsize=7)
        fig.autofmt_xdate()
        imgs["trend"] = png(fig)
    return imgs


def _df_rows(df: pd.DataFrame, cols=None):
    cols = cols or list(df.columns)
    return [cols] + [[("" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v))) for v in row]
                     for row in df[cols].itertuples(index=False)]


# ---------------- Word ----------------
def make_docx(s: dict, imgs: dict) -> bytes:
    from docx import Document
    from docx.shared import Inches
    doc = Document()
    doc.add_heading(s["title"], 0)
    doc.add_paragraph(f"Generated: {s['generated']}" + (f"   |   Profile: {s['profile']}" if s["profile"] else ""))
    doc.add_paragraph(f"Filters used: {s['filters']}")
    doc.add_paragraph(f"Date range: {s['date_range']}")

    def table(rows):
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Light Grid Accent 1"
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                t.cell(i, j).text = str(v)

    doc.add_heading("1. Dataset summary", 1)
    doc.add_paragraph(f"Total analysed comments: {s['total']}")
    if s["avg_score"] is not None:
        doc.add_paragraph(f"Average sentiment score: {s['avg_score']} (-1 very negative, +1 very positive; engine dependent)")
    if s["languages"]:
        doc.add_paragraph("Languages: " + ", ".join(f"{k} ({v})" for k, v in s["languages"].items()))
    doc.add_heading("2. Sentiment distribution", 1)
    if s["counts"]:
        table([["Sentiment", "Comments", "%"]] + [[k, v, s["pct"][k]] for k, v in s["counts"].items()])
    if "sentiment" in imgs:
        doc.add_picture(io.BytesIO(imgs["sentiment"]), width=Inches(3.2))
    doc.add_heading("3. Emotion distribution", 1)
    if "emotion" in imgs:
        doc.add_picture(io.BytesIO(imgs["emotion"]), width=Inches(5))
    doc.add_heading("4. Aspect-wise sentiment", 1)
    if len(s["aspect_table"]):
        table(_df_rows(s["aspect_table"]))
    if "aspects" in imgs:
        doc.add_picture(io.BytesIO(imgs["aspects"]), width=Inches(5.8))
    if "trend" in imgs:
        doc.add_heading("Trend over time", 2)
        doc.add_picture(io.BytesIO(imgs["trend"]), width=Inches(5.8))
    doc.add_heading("5. Focus areas (Hostel, Sports, Teaching)", 1)
    if not s["focus"]:
        doc.add_paragraph("No Hostel, Sports or Teaching aspects were mentioned in the selected feedback.")
    for name, f in s["focus"].items():
        r = f["row"]
        doc.add_heading(name, 2)
        doc.add_paragraph(f"{int(r['Mentions'])} mentions: {int(r['Positive'])} positive, {int(r['Negative'])} negative, "
                          f"{int(r['Neutral'])} neutral, {int(r['Mixed'])} mixed.")
        for e in f["positive_examples"]:
            doc.add_paragraph(f"Positive: \u201c{e}\u201d", style="List Bullet")
        for e in f["negative_examples"]:
            doc.add_paragraph(f"Negative: \u201c{e}\u201d", style="List Bullet")
    doc.add_heading("6. Key positive themes", 1)
    if len(s["praise"]):
        table(_df_rows(s["praise"]))
    else:
        doc.add_paragraph("No positive aspect mentions found.")
    doc.add_heading("7. Common complaints and areas for improvement", 1)
    if len(s["complaints"]):
        table(_df_rows(s["complaints"]))
    else:
        doc.add_paragraph("No negative aspect mentions found.")
    doc.add_heading("8. Conclusion and recommendations", 1)
    doc.add_paragraph(s["conclusion"])
    for r in s["recommendations"]:
        doc.add_paragraph(r, style="List Bullet")
    for m in s["maintain"]:
        doc.add_paragraph("Maintain: " + m, style="List Bullet")
    doc.add_paragraph("Automated analysis supports - and does not replace - management judgement. "
                      "Aspect detection is keyword based and sentiment models can make mistakes.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------- PDF ----------------
def _pdf_font():
    """Register a Unicode font that covers Devanagari when one exists (Windows ships Nirmala)."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    for path in (r"C:\Windows\Fonts\Nirmala.ttf", r"C:\Windows\Fonts\Nirmala.ttc",
                 "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
                 "/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc"):
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont("CVUni", path, subfontIndex=0) if path.endswith(".ttc") else TTFont("CVUni", path))
                return "CVUni", True
            except Exception:
                continue
    return "Helvetica", False


def make_pdf(s: dict, imgs: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font, unicode_ok = _pdf_font()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName=font, fontSize=9.5, leading=13)
    h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName=font, spaceBefore=10)
    title = ParagraphStyle("t", parent=ss["Title"], fontName=font)
    cell = ParagraphStyle("c", parent=body, fontSize=8, leading=10)

    def txt(v):
        v = str(v)
        return escape(v if unicode_ok else v.encode("cp1252", "replace").decode("cp1252"))

    def P(v, st=body):
        return Paragraph(txt(v), st)

    story = [P(s["title"], title), P(f"Generated: {s['generated']}" + (f" | Profile: {s['profile']}" if s["profile"] else "")),
             P(f"Filters used: {s['filters']}"), P(f"Date range: {s['date_range']}"), Spacer(1, 6)]
    if not unicode_ok:
        story.append(P("Note: no Devanagari-capable font was found, so Hindi/Marathi characters in quoted examples show as '?'. "
                       "Use the Word or Excel export for the original text."))

    def table(df):
        rows = _df_rows(df)
        data = [[Paragraph(txt(c), cell) for c in r] for r in rows]
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EAF6")),
                               ("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    def img(key, width):
        if key in imgs:
            w, h = ImageReader(io.BytesIO(imgs[key])).getSize()
            return Image(io.BytesIO(imgs[key]), width=width, height=width * h / w)
        return Spacer(1, 1)

    story += [P("1. Dataset summary", h1), P(f"Total analysed comments: {s['total']}")]
    if s["avg_score"] is not None:
        story.append(P(f"Average sentiment score: {s['avg_score']} (-1 very negative to +1 very positive; depends on the engine)"))
    if s["languages"]:
        story.append(P("Languages: " + ", ".join(f"{k} ({v})" for k, v in s["languages"].items())))
    story.append(P("2. Sentiment distribution", h1))
    if s["counts"]:
        story.append(table(pd.DataFrame([[k, v, s["pct"][k]] for k, v in s["counts"].items()], columns=["Sentiment", "Comments", "%"])))
    story += [img("sentiment", 7 * cm), KeepTogether([P("3. Emotion distribution", h1), img("emotion", 12 * cm)]),
              P("4. Aspect-wise sentiment", h1)]
    if len(s["aspect_table"]):
        story.append(table(s["aspect_table"]))
    story += [Spacer(1, 6), img("aspects", 14 * cm)]
    if "trend" in imgs:
        story += [KeepTogether([P("Trend over time", h1), img("trend", 14 * cm)])]
    story.append(P("5. Focus areas (Hostel, Sports, Teaching)", h1))
    if not s["focus"]:
        story.append(P("No Hostel, Sports or Teaching aspects were mentioned in the selected feedback."))
    for name, f in s["focus"].items():
        r = f["row"]
        story.append(P(f"<b>{name}</b>: {int(r['Mentions'])} mentions - {int(r['Positive'])} positive, {int(r['Negative'])} negative, "
                       f"{int(r['Neutral'])} neutral, {int(r['Mixed'])} mixed."))
        for e in f["positive_examples"]:
            story.append(P(f"+ \u201c{e}\u201d"))
        for e in f["negative_examples"]:
            story.append(P(f"- \u201c{e}\u201d"))
    story.append(P("6. Key positive themes", h1))
    story.append(table(s["praise"]) if len(s["praise"]) else P("No positive aspect mentions found."))
    story.append(P("7. Common complaints and areas for improvement", h1))
    story.append(table(s["complaints"]) if len(s["complaints"]) else P("No negative aspect mentions found."))
    story += [P("8. Conclusion and recommendations", h1), P(s["conclusion"])]
    story += [P("\u2022 " + r) for r in s["recommendations"]] + [P("\u2022 Maintain: " + m) for m in s["maintain"]]
    story.append(P("Automated analysis supports - and does not replace - management judgement. "
                   "Aspect detection is keyword based and sentiment models can make mistakes."))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                      title=s["title"]).build(story)
    return buf.getvalue()


# ---------------- Excel / CSV ----------------
def _export_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(safe_cell)
    return out


def to_csv(df: pd.DataFrame) -> bytes:
    return _export_frame(df).to_csv(index=False).encode("utf-8-sig")


def to_excel(s: dict, comments: pd.DataFrame, agg: pd.DataFrame, rows: pd.DataFrame | None = None) -> bytes:
    buf = io.BytesIO()
    summary = pd.DataFrame([("Report", s["title"]), ("Generated", s["generated"]), ("Profile", s["profile"]),
                            ("Filters used", s["filters"]), ("Date range", s["date_range"]), ("Total comments", s["total"]),
                            ("Average sentiment score", s["avg_score"])] +
                           [(f"Sentiment: {k}", f"{v} ({s['pct'][k]}%)") for k, v in s["counts"].items()],
                           columns=["Item", "Value"])
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        summary.to_excel(xl, sheet_name="Summary", index=False)
        _export_frame(comments).to_excel(xl, sheet_name="Comments", index=False)
        s["aspect_table"].to_excel(xl, sheet_name="Aspect summary", index=False)
        _export_frame(agg).to_excel(xl, sheet_name="Aspect per comment", index=False)
        if len(s["complaints"]):
            _export_frame(s["complaints"]).to_excel(xl, sheet_name="Complaints", index=False)
        if len(s["praise"]):
            _export_frame(s["praise"]).to_excel(xl, sheet_name="Praise", index=False)
    return buf.getvalue()
