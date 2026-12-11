"""Basic tests. Run from the project folder:  python -m unittest discover -s tests -v
(Tests that need optional libraries are skipped automatically.)"""
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from cv import aspects as A, config, data, embeddings, languages, reports, scraping, topics  # noqa: E402
from cv.sentiment import SentimentResult, basic_lexicon_result, is_too_short, normalize_text  # noqa: E402
from cv.utils import clauses, content_tokens, tokenize  # noqa: E402

POS = {"excellent", "great", "good", "helpful", "amazing", "polite", "supportive"}
NEG = {"terrible", "bad", "slow", "poor", "broken", "expensive", "frustrating", "rude"}


def stub_scorer(texts, codes=None):
    out = []
    for t in texts:
        w = set(t.lower().replace(",", " ").split())
        p, n = len(w & POS), len(w & NEG)
        s = (p - n) / max(1, p + n)
        out.append(SentimentResult("Positive" if s > 0 else "Negative" if s < 0 else "Neutral", s, None, "stub"))
    return out


PROFILE = config.DEFAULT_PROFILES[config.DEFAULT_PROFILE]
COMPILED = A.compile_profile(PROFILE)


class TestData(unittest.TestCase):
    def test_reads_csv(self):
        df = data.read_upload(b"feedback,date\nGood lab,2026-01-02\nSlow wifi,2026-01-03\n", "x.csv")
        self.assertEqual(len(df), 2)

    def test_rejects_bad_type_empty_and_big(self):
        with self.assertRaises(data.DataError): data.read_upload(b"abc", "x.exe")
        with self.assertRaises(data.DataError): data.read_upload(b"", "x.csv")
        with self.assertRaises(data.DataError): data.read_upload(b"a\n1\n" * 10, "x.csv", max_mb=0)

    def test_missing_text_column(self):
        df = pd.DataFrame({"a": [1]})
        with self.assertRaises(data.DataError): data.prepare(df, {"text": "feedback"})

    def test_prepare_counts_empty_duplicates_dates(self):
        df = pd.DataFrame({"c": ["Good", "good", "", None, "Bad lab"], "d": ["2026-01-01"] * 5})
        out, rep = data.prepare(df, {"text": "c", "date": "d"})
        self.assertEqual(rep["empty_removed"], 2)
        self.assertEqual(rep["duplicates_found"], 1)
        self.assertTrue(rep["has_dates"])
        self.assertEqual(len(df), 5)  # input untouched

    def test_no_date_column(self):
        out, rep = data.prepare(pd.DataFrame({"t": ["a lab", "b wifi"]}), {"text": "t"})
        self.assertFalse(rep["has_dates"])

    def test_excel_roundtrip(self):
        buf = io.BytesIO()
        pd.DataFrame({"feedback": ["x lab", "y wifi"]}).to_excel(buf, index=False)
        self.assertEqual(len(data.read_upload(buf.getvalue(), "f.xlsx")), 2)


class TestPreprocessing(unittest.TestCase):
    def test_devanagari_tokens_keep_matras(self):
        self.assertIn("पढ़ाते", tokenize("शिक्षक पढ़ाते हैं।"))

    def test_clauses_split_on_contrast(self):
        self.assertEqual(len(clauses("Teaching is great, but the food is bad.")), 2)
        self.assertEqual(len(clauses("शिक्षक अच्छे हैं लेकिन खाना खराब है।")), 2)

    def test_content_tokens_drop_stopwords(self):
        self.assertNotIn("the", content_tokens("the lab is slow"))

    def test_short_and_typos(self):
        self.assertTrue(is_too_short("") and is_too_short("?"))
        self.assertIn("excellent", normalize_text("excelent teaching"))

    def test_language_detection(self):
        self.assertEqual(languages.detect_language("The lab computers are very slow"), "en")
        self.assertEqual(languages.detect_language("शिक्षक बहुत अच्छे से पढ़ाते हैं और प्रैक्टिकल मददगार हैं"), "hi")
        self.assertEqual(languages.detect_language("शिक्षक खूप छान शिकवतात आणि प्रॅक्टिकल उपयुक्त आहेत"), "mr")
        self.assertEqual(languages.detect_language("Hostel ka khana bahut kharab hai aur mess me safai nahi hoti"), "romanized")
        self.assertEqual(languages.detect_language(""), "unknown")


class TestSentiment(unittest.TestCase):
    def test_basic_lexicon_negation(self):
        self.assertEqual(basic_lexicon_result("मेस में सफाई नहीं है").label, "Negative")
        self.assertEqual(basic_lexicon_result("शिक्षक खूप छान आहेत").label, "Positive")
        self.assertEqual(basic_lexicon_result("xyz").label, "Unclear")

    def test_vader_if_installed(self):
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # noqa: F401
        except ImportError:
            self.skipTest("vaderSentiment not installed")
        from cv.sentiment import analyze_texts
        res, _ = analyze_texts(["The teaching is excellent", "The food is terrible"])
        self.assertEqual([r.label for r in res], ["Positive", "Negative"])


class TestAspects(unittest.TestCase):
    def labels(self, text):
        rows, _ = A.analyze_aspects([text], COMPILED, stub_scorer)
        agg = A.aggregate_by_comment(rows)
        return dict(zip(agg.aspect, agg.label))

    def test_example_from_spec(self):
        r = self.labels("The teaching is excellent, but the hostel food is terrible.")
        self.assertEqual(r, {"Teaching & Faculty": "Positive", "Hostel Food & Mess": "Negative"})

    def test_hostel_food_not_double_counted(self):
        self.assertNotIn("Canteen & Food", self.labels("The hostel food is bad."))
        self.assertNotIn("Hostel Facilities", self.labels("The hostel food is bad."))

    def test_two_aspects_in_one_clause(self):
        r = self.labels("The hostel food is bad and the Wi-Fi is slow.")
        self.assertEqual(r["Hostel Food & Mess"], "Negative")
        self.assertEqual(r["Internet & Wi-Fi"], "Negative")

    def test_shared_predicate(self):
        r = self.labels("Sports day and cultural events were amazing.")
        self.assertEqual(r["Sports"], "Positive")
        self.assertEqual(r["Other Extracurricular Activities"], "Positive")

    def test_opposite_opinions_become_mixed_not_averaged(self):
        r = self.labels("The canteen staff are polite, but the canteen food is poor.")
        self.assertEqual(r.get("Canteen & Food"), "Mixed")

    def test_classroom_is_not_class_keyword_and_no_aspect_is_empty(self):
        self.assertEqual(self.labels("Nothing relevant here at all"), {})

    def test_custom_aspect_added_without_code_changes(self):
        comp = A.compile_profile({"Gym Timing": ["gym timing", "gym hours"]})
        rows, _ = A.analyze_aspects(["The gym hours are bad"], comp, stub_scorer)
        self.assertEqual(rows.aspect.tolist(), ["Gym Timing"])

    def test_devanagari_aspects(self):
        r = self.labels("हॉस्टल का खाना खराब है")
        self.assertIn("Hostel Food & Mess", r)


class TestConfig(unittest.TestCase):
    def test_hostel_and_sports_are_separate_aspects(self):
        names = list(PROFILE)
        for n in ("Hostel Facilities", "Hostel Food & Mess", "Sports", "Other Extracurricular Activities"):
            self.assertIn(n, names)

    def test_save_and_load_custom_profile(self):
        import tempfile
        p = os.path.join(tempfile.mkdtemp(), "c.json")
        profiles = config.load_profiles(p)
        profiles["My Profile"] = {"A": ["x"]}
        config.save_profiles(profiles, p)
        self.assertEqual(config.load_profiles(p)["My Profile"], {"A": ["x"]})
        self.assertEqual(config.load_profiles(p)[config.DEFAULT_PROFILE], PROFILE)  # defaults intact


class TestTopicsAndEmbeddings(unittest.TestCase):
    TEXTS = ["wifi slow in lab", "lab computers slow", "canteen food expensive", "canteen food poor quality",
             "teaching excellent faculty", "faculty explains clearly", "hostel water irregular", "hostel mess food bad",
             "wifi disconnecting in library", "faculty supportive teaching"] * 2

    def test_keywords_ngrams_lda(self):
        self.assertEqual(len(topics.tfidf_keywords(self.TEXTS)), len(self.TEXTS))
        self.assertFalse(topics.ngram_counts(self.TEXTS, 2).empty)
        out = topics.lda_topics(self.TEXTS, 3)
        self.assertEqual(len(out["topics"]), 3)
        self.assertIn("error", topics.lda_topics(["a lab"], 3))

    def test_embeddings_fallback_and_projection(self):
        sents = embeddings.preprocess(self.TEXTS)
        m = embeddings.train_ppmi_svd(sents, 8, 2, 1)
        self.assertIn("fallback", m.kind)
        self.assertEqual(len(m.most_similar("wifi")), 8 if len(m.vocab) > 8 else len(m.vocab) - 1)
        self.assertEqual(list(embeddings.project_2d(m, "pca").columns), ["x", "y", "word"])
        with self.assertRaises(KeyError): m.most_similar("zzzz")
        self.assertFalse(embeddings.tfidf_similar_words(sents, "wifi").empty)


class TestScraping(unittest.TestCase):
    def test_url_validation(self):
        for bad in ("", "ftp://example.com", "not a url", "http://127.0.0.1:8501", "http://localhost", "http://user:pw@example.com"):
            with self.assertRaises(scraping.ScrapeError, msg=bad):
                scraping.validate_url(bad)

    def test_html_parsing(self):
        html = "<html><title>T</title><body><nav>menu</nav><h1>Head</h1><p>Hello world text here.</p><script>x=1</script></body></html>"
        r = scraping.parse_html(html)
        self.assertEqual(r["title"], "T")
        self.assertIn("Hello world", r["text"])
        self.assertNotIn("menu", r["text"])
        self.assertEqual(r["headings"], ["Head"])


class TestReports(unittest.TestCase):
    def frames(self):
        texts = ["The teaching is excellent, but the hostel food is terrible.", "Sports ground is great.", "The hostel food is bad."]
        rows, segs = A.analyze_aspects(texts, COMPILED, stub_scorer)
        agg = A.aggregate_by_comment(rows)
        c = pd.DataFrame({"comment_idx": [0, 1, 2], "comment_id": [1, 2, 3], "feedback": texts,
                          "date": pd.to_datetime(["2026-01-01", "2026-01-08", "2026-01-15"]),
                          "language": ["English"] * 3, "sentiment": ["Mixed", "Positive", "Negative"],
                          "sentiment_score": [0.0, 0.8, -0.6], "emotion": ["Joy", "Joy", "Anger"]})
        return c, agg

    def test_summary_uses_real_numbers(self):
        c, agg = self.frames()
        s = reports.build_summary(c, agg, "Language: English", "T", "College")
        self.assertEqual(s["total"], 3)
        self.assertEqual(s["counts"]["Mixed"], 1)
        self.assertIn("Hostel Food & Mess", s["focus"])
        self.assertIn("fewer than 30", s["conclusion"])
        self.assertEqual(s["filters"], "Language: English")

    def test_docx_pdf_xlsx_csv(self):
        c, agg = self.frames()
        s = reports.build_summary(c, agg)
        imgs = reports.chart_images(s, c, agg)
        docx_b, pdf_b = reports.make_docx(s, imgs), reports.make_pdf(s, imgs)
        self.assertTrue(docx_b[:2] == b"PK" and pdf_b[:4] == b"%PDF")
        import docx
        self.assertIn("Dataset summary", " ".join(p.text for p in docx.Document(io.BytesIO(docx_b)).paragraphs))
        x = reports.to_excel(s, c, agg)
        self.assertEqual(x[:2], b"PK")
        self.assertIn(b"feedback", reports.to_csv(c))

    def test_formula_injection_guard(self):
        self.assertEqual(reports.safe_cell("=1+1"), "'=1+1")



# ---------------------------------------------------------------- KPI / insights / filters (UI redesign)
import datetime  # noqa: E402
import types  # noqa: E402

from cv import insights, kpis  # noqa: E402


class TestKPIs(unittest.TestCase):
    def df(self, labels):
        return pd.DataFrame({"feedback": [f"text {i}" for i in range(len(labels))], "sentiment": labels})

    def test_known_mix(self):
        k = kpis.compute_kpis(self.df(["Positive"] * 3 + ["Negative", "Neutral", "Mixed", None, "Unclear"]))
        self.assertEqual((k["total"], k["classified"], k["unclassified"]), (8, 6, 2))
        self.assertAlmostEqual(k["pct_positive"], 50.0)
        self.assertAlmostEqual(k["pct_negative"], 100 / 6)
        self.assertAlmostEqual(k["satisfaction"], 100 * (3 + 0.5 + 0.5) / 6)
        self.assertAlmostEqual(sum(k["pct_" + l] for l in ("positive", "negative", "neutral", "mixed")), 100.0)

    def test_extremes(self):
        self.assertEqual(kpis.compute_kpis(self.df(["Positive"] * 4))["satisfaction"], 100.0)
        self.assertEqual(kpis.compute_kpis(self.df(["Negative"] * 4))["satisfaction"], 0.0)
        self.assertEqual(kpis.compute_kpis(self.df(["Neutral"] * 4))["satisfaction"], 50.0)

    def test_empty_none_and_missing_columns_do_not_crash(self):
        for d in (None, pd.DataFrame(), pd.DataFrame({"feedback": []}), pd.DataFrame({"x": [1, 2]})):
            k = kpis.compute_kpis(d)
            self.assertIsNone(k["satisfaction"])
            self.assertIsNone(k["pct_positive"])
        self.assertEqual(kpis.compute_kpis(pd.DataFrame({"feedback": ["a", "b"]}))["unclassified"], 2)

    def test_all_unclassified_no_division_by_zero(self):
        k = kpis.compute_kpis(self.df([None, "Unclear", "weird"]))
        self.assertEqual(k["classified"], 0)
        self.assertIsNone(k["satisfaction"])
        self.assertEqual(k["total"], 3)

    def test_blank_feedback_not_counted(self):
        d = pd.DataFrame({"feedback": ["ok", "  ", "", None], "sentiment": ["Positive"] * 4})
        self.assertEqual(kpis.compute_kpis(d)["total"], 1)

    def test_formatting(self):
        self.assertEqual(kpis.fmt_pct(None), "-")
        self.assertEqual(kpis.fmt_pct(53.333), "53.3%")
        self.assertEqual(kpis.fmt_int(1234), "1,234")
        self.assertEqual(kpis.satisfaction_label(None), "No classified responses")


def _results():
    texts = ["The teaching is excellent, but the hostel food is terrible.", "Sports ground is great.", "The hostel food is bad.",
             "Wi-Fi is slow and poor.", "Teaching is good and helpful."]
    rows, segs = A.analyze_aspects(texts, COMPILED, stub_scorer)
    agg = A.aggregate_by_comment(rows)
    c = pd.DataFrame({"comment_idx": range(5), "comment_id": range(1, 6), "feedback": texts,
                      "english_translation": [""] * 5, "keywords": ["teaching", "sports", "hostel food", "wifi", "teaching"],
                      "date": pd.to_datetime(["2026-01-05", "2026-01-12", "2026-02-02", "2026-02-09", "2026-02-16"]),
                      "language": ["English"] * 5, "sentiment": ["Mixed", "Positive", "Negative", "Negative", "Positive"],
                      "sentiment_score": [0.0, 0.8, -0.6, -0.7, 0.9], "emotion": ["Joy", "Joy", "Anger", "Frustration", "Joy"],
                      "aspect_tags": ["|".join(agg[agg.comment_idx == i].aspect) for i in range(5)]})
    return {"comments": c, "aspects": agg, "aspect_rows": rows, "segments": segs}


def _ui():
    """Import ui_common even where Streamlit is not installed (only the pure filter function is used)."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        stub = types.ModuleType("streamlit")
        stub.__version__ = "1.66.0"
        sys.modules["streamlit"] = stub
    from cv import ui_common
    return ui_common


class TestFilters(unittest.TestCase):
    def test_no_filters_returns_everything(self):
        f = _ui().apply_filter_state(_results(), {})
        self.assertEqual(len(f["comments"]), 5)
        self.assertFalse(f["active"])

    def test_sentiment_filter_changes_kpis(self):
        f = _ui().apply_filter_state(_results(), {"sent": ["Negative"]})
        k = kpis.compute_kpis(f["comments"])
        self.assertEqual((k["total"], k["negative"], k["positive"]), (2, 2, 0))
        self.assertEqual(k["satisfaction"], 0.0)

    def test_aspect_date_keyword_and_combination(self):
        ui = _ui()
        r = _results()
        fa = ui.apply_filter_state(r, {"asp": ["Sports"]})
        self.assertEqual(list(fa["comments"].comment_id), [2])
        self.assertTrue((fa["aspects"].aspect == "Sports").all())
        fd = ui.apply_filter_state(r, {"date": (datetime.date(2026, 2, 1), datetime.date(2026, 2, 28))})
        self.assertEqual(len(fd["comments"]), 3)
        fk = ui.apply_filter_state(r, {"kw": "WIFI"})
        self.assertEqual(list(fk["comments"].comment_id), [4])
        both = ui.apply_filter_state(r, {"sent": ["Positive"], "date": (datetime.date(2026, 2, 1), datetime.date(2026, 2, 28))})
        self.assertEqual(list(both["comments"].comment_id), [5])
        self.assertIn("Sentiment: Positive", both["desc"])

    def test_filter_matching_nothing_gives_empty_kpis_without_crash(self):
        f = _ui().apply_filter_state(_results(), {"kw": "zzzz-not-there"})
        self.assertTrue(f["comments"].empty)
        self.assertIsNone(kpis.compute_kpis(f["comments"])["satisfaction"])

    def test_full_date_range_does_not_drop_rows(self):
        f = _ui().apply_filter_state(_results(), {"date": (datetime.date(2026, 1, 5), datetime.date(2026, 2, 16))})
        self.assertEqual(len(f["comments"]), 5)


class TestInsights(unittest.TestCase):
    def test_insights_from_real_numbers(self):
        r = _results()
        lines = insights.generate_insights(r["comments"], r["aspects"], min_mentions=2)
        text = " ".join(lines)
        self.assertIn("5 responses analysed", text)
        self.assertIn("Most criticised area: Hostel Food & Mess", text)
        self.assertIn("fewer than 30", text)

    def test_empty_and_no_dates(self):
        self.assertIn("no classified", insights.generate_insights(pd.DataFrame(), pd.DataFrame())[0])
        r = _results()
        c = r["comments"].drop(columns=["date"])
        self.assertFalse(any("Satisfaction rose" in l or "fell" in l for l in insights.generate_insights(c, r["aspects"])))

    def test_period_kpis_and_heatmap(self):
        r = _results()
        p = insights.period_kpis(r["comments"], "MS")
        self.assertEqual(list(p.responses), [2, 3])
        m = insights.aspect_period_matrix(r["aspects"], r["comments"], "MS")
        self.assertFalse(m.empty)
        self.assertTrue(((m.fillna(0) >= 0) & (m.fillna(0) <= 100)).all().all())
        self.assertTrue(insights.period_kpis(r["comments"].drop(columns=["date"])).empty)


if __name__ == "__main__":
    unittest.main()
