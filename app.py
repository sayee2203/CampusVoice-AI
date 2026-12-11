"""CampusVoice AI v2 - Streamlit entry point.  Run:  python -m streamlit run app.py
(The original v1 app is preserved in backup_v1/app.py.)"""
import streamlit as st

st.set_page_config(page_title="CampusVoice AI", page_icon="\U0001F393", layout="wide", initial_sidebar_state="expanded")

from cv import ui_common as ui  # noqa: E402
from cv import pages_admin as pa, pages_labs as pl, pages_main as pm  # noqa: E402

ui.inject_css()
ui.init_state()

# (sidebar group, name, function, material icon, url path)
PAGES = [
    ("Analytics", "Dashboard Overview", pm.page_dashboard, ":material/dashboard:", "dashboard"),
    ("Analytics", "Feedback Analysis", pm.page_feedback_analysis, ":material/forum:", "feedback"),
    ("Analytics", "Sentiment Analysis", pm.page_sentiment_hub, ":material/sentiment_satisfied:", "sentiment"),
    ("Analytics", "Topic Analysis", pm.page_topics, ":material/category:", "topics"),
    ("Analytics", "Trends & Insights", pm.page_trends, ":material/trending_up:", "trends"),
    ("Analytics", "Reports & Downloads", pa.page_reports, ":material/download:", "reports"),
    ("Data & tools", "Upload & Data", pm.page_upload, ":material/upload_file:", "upload"),
    ("Data & tools", "Settings & Aspects", pa.page_settings, ":material/tune:", "settings"),
    ("Data & tools", "Web Scraping Lab", pl.page_scraping, ":material/travel_explore:", "scraping-lab"),
    ("Data & tools", "Word2Vec Lab", pl.page_word2vec, ":material/hub:", "word2vec-lab"),
    ("Data & tools", "About & Help", pa.page_about, ":material/help:", "about"),
]
pages = {name: st.Page(fn, title=name, icon=icon, url_path=None if i == 0 else path, default=(i == 0))
         for i, (_, name, fn, icon, path) in enumerate(PAGES)}
ui.PAGE_OBJS.clear()
ui.PAGE_OBJS.update(pages)
try:
    nav = st.navigation(list(pages.values()), position="hidden")  # we draw our own grouped sidebar below
except TypeError:  # older Streamlit without position="hidden": fall back to the default navigation
    nav = st.navigation(list(pages.values()))

with st.sidebar:
    ui.brand()
    group = None
    for g, name, _, icon, _ in PAGES:
        if g != group:
            ui.nav_label(g)
            group = g
        st.page_link(pages[name], label=name, icon=icon)
    ui.nav_label("Feedback profile")
    st.selectbox("Feedback profile", list(st.session_state.profiles), key="profile_name", label_visibility="collapsed",
                 help="Changes the aspects and keywords used. Your data is never modified.")
    r = st.session_state.results
    st.caption(f"Analysed: {len(r['comments']):,} comments" if r is not None else "No analysis yet - open Upload & Data.")

nav.run()
