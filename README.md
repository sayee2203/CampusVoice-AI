# CampusVoice AI v2

Multilingual (English / Hindi / Marathi) feedback analysis: sentiment, aspect-based sentiment, emotion, topics,
reports (PDF / Word / Excel / CSV), plus a Web Scraping Lab and a Word2Vec Lab.
Your original v1 files are preserved in `backup_v1/`; `nlp_pipeline.py` and `train_classifier.py` are unchanged and still work.

## UI redesign (v2.1)
- Modern navy / white / light-grey theme with teal accents (`.streamlit/config.toml` + `cv/theme.py`); run the app from this folder so the theme loads.
- Sidebar: logo, grouped navigation (**Analytics**: Dashboard Overview, Feedback Analysis, Sentiment Analysis, Topic Analysis, Trends & Insights, Reports & Downloads; **Data & tools**: Upload & Data, Settings & Aspects, Web Scraping Lab, Word2Vec Lab, About & Help) and the feedback-profile selector.
- Dashboard order: title and subtitle, 4 KPI cards, filters (date range, sentiment, aspect, emotion, language, keyword search), sentiment distribution, topic-wise analysis, trends over time, recent feedback table, report exports.
- KPI cards (calculated in `cv/kpis.py`, always from the filtered data): Total feedback; Positive and Negative (count and % of *classified* responses; missing/"Unclear" sentiment is excluded); Overall satisfaction = 100 x (Positive + 0.5 x Neutral + 0.5 x Mixed) / classified responses.
- Feedback Analysis = explorer + aspect-based sentiment + languages (tabs); Sentiment Analysis = sentiment + emotions (tabs). Nothing from v2.0 was removed.
- New **Trends & Insights** page: rule-based insights built only from the data, satisfaction over time, volume by sentiment, and an aspect x period "% negative" heat-map.
- Needs Streamlit 1.46 or newer (`pip install -U streamlit`).

## Install and run (Windows, VS Code terminal in this folder)
```
pip install -r requirements.txt
python -m streamlit run app.py
```
Optional extras (the app tells you what is missing and keeps working without them):
```
pip install transformers torch      # pretrained sentiment / emotion models
pip install deep-translator         # Hindi/Marathi -> English translation
pip install gensim                  # real Word2Vec (use Python 3.12; not available on 3.14 yet)
pip install wordcloud keybert       # word cloud, KeyBERT
```
Run the tests: `python -m unittest discover -s tests -v`

## Folder layout
| Path | Purpose |
|---|---|
| `app.py` | v2 entry point: navigation, profile selector, global filters |
| `cv/config.py` | profiles and aspect keywords (Hostel, Sports, Teaching, ...); custom edits go to `aspects_config.json` |
| `cv/data.py` | CSV/Excel validation, column mapping, missing/duplicate checks |
| `cv/languages.py` | language detection (Devanagari, Hinglish, mixed) and optional translation |
| `cv/sentiment.py` | VADER baseline, optional Hugging Face model, low-reliability Hindi/Marathi word list |
| `cv/emotion.py` | optional pretrained emotion model with word-list fallback |
| `cv/aspects.py` | aspect detection and per-aspect sentiment (never averaged) |
| `cv/topics.py` | TF-IDF, frequency, n-grams, LDA, optional KeyBERT / word cloud |
| `cv/pipeline.py` | ties everything together |
| `cv/reports.py` | PDF, DOCX, Excel, CSV |
| `cv/scraping.py`, `cv/embeddings.py` | the two labs |
| `cv/pages_*.py`, `cv/ui_common.py`, `cv/charts.py` | Streamlit pages, shared UI, Plotly charts |
| `sample_feedback_v2.csv` | synthetic sample (dates, Hindi, Marathi, Hinglish) |
| `sample_feedback.csv`, `train_classifier.py`, `nlp_pipeline.py` | original v1 files |

## How to use each feature
1. **Upload & Data**: upload CSV/.xlsx (max 25 MB) or load the sample; pick the feedback column (required), date and language columns (optional); review the quality report; click *Analyse feedback*.
2. **Dashboard**: KPIs, donut, emotions, trend over time (needs a date column), aspect-wise sentiment, complaints and praise, table.
3. **Sidebar filters** (sentiment, aspect, emotion, language, date range, keyword) change every chart, table and report.
4. **Sentiment**: distribution, VADER vs transformer comparison, try-your-own-text.
5. **Aspect-Based Sentiment**: per-aspect results with evidence; test any sentence.
6. **Emotion**: distribution, confidence, examples.
7. **Topics & Keywords**: TF-IDF, frequency, 1-3-grams, LDA topics from your data, complaints/praise.
8. **Multilingual**: language mix, original vs machine translation, per-language warnings.
9. **Feedback Explorer**: search, sort, choose columns, inspect one comment.
10. **Reports**: generate PDF / Word / Excel / CSV for the filtered data (filters and date range are printed in the report).
11. **Settings & Aspects**: engines, translation, edit aspects and keywords, create profiles (College, Course & Teacher, Hostel & Campus, Event, Customer). Defaults in code are never overwritten; delete `aspects_config.json` to reset.
12. **Web Scraping Lab / Word2Vec Lab**: separate from your feedback data.

## Internet / first-time downloads
- Offline: VADER, word lists, aspects, topics, reports, scraping parsers.
- Download on first use: Hugging Face models (`cardiffnlp/twitter-xlm-roberta-base-sentiment` ~1.1 GB, `cardiffnlp/twitter-roberta-base-sentiment-latest` ~500 MB, `j-hartmann/emotion-english-distilroberta-base` ~330 MB), KeyBERT's model.
- Needs internet each time: translation, the Web Scraping Lab.

## Limitations (please read before presenting results)
- VADER is English-only. Hindi/Marathi/Hinglish use a multilingual model, translation, or a small word list marked low reliability.
- Public models support Marathi weakly; check Marathi results by hand. The sample Hindi/Marathi lines were written for testing; have a native speaker verify them.
- Aspect detection is keyword based: unlisted aspects are missed and sarcasm is not understood.
- The emotion transformer is English-only (other languages need a translation).
- No model here is trained on your data. Agreement between VADER and a transformer is not accuracy; hand-label a sample to measure accuracy.
- With fewer than ~30 comments, percentages and topics are unstable.
- Word2Vec on a few hundred short comments gives noisy neighbours; without `gensim` a clearly labelled PPMI+SVD fallback is used.
- PDF export needs a Devanagari-capable font for Hindi/Marathi quotes (Windows' Nirmala is detected); otherwise those characters show as `?` (Word/Excel exports keep them).
- The Streamlit interface could not be run in the environment where this code was written; unit tests cover the core logic.
