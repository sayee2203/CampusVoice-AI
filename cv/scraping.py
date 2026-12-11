"""Web Scraping Lab backend (NLP Assignment 1). Kept completely separate from the feedback dataset.

Safety rules built in: http/https only, private/local addresses blocked, robots.txt honoured, one request per
host every 2 s, size and time limits, no login/CAPTCHA/paywall bypass, manual redirect checking.
"""
from __future__ import annotations

import ipaddress
import socket
import time
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import pandas as pd

from .utils import content_tokens, split_sentences, tokenize

UA = "CampusVoiceAI-EduBot/1.0 (student NLP assignment)"
MAX_BYTES = 2_000_000
MIN_DELAY = 2.0
_last_hit: dict[str, float] = {}


class ScrapeError(Exception):
    """User-facing scraping problem."""


def validate_url(url: str) -> str:
    url = (url or "").strip()
    if not url or len(url) > 2000:
        raise ScrapeError("Enter a URL (max 2000 characters).")
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ScrapeError("The URL must start with http:// or https://")
    if not p.hostname:
        raise ScrapeError("That does not look like a valid URL.")
    if p.username or p.password:
        raise ScrapeError("URLs containing a username or password are not allowed.")
    try:
        infos = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == "https" else 80))
    except socket.gaierror:
        raise ScrapeError(f"Could not find the host '{p.hostname}'. Check the spelling and your internet connection.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ScrapeError("Local and private-network addresses are blocked for safety.")
    return url


def _rate_limit(host: str):
    wait = MIN_DELAY - (time.time() - _last_hit.get(host, 0))
    if wait > 0:
        time.sleep(wait)
    _last_hit[host] = time.time()


def robots_allowed(url: str, session) -> tuple[bool, str]:
    p = urlparse(url)
    robots = f"{p.scheme}://{p.netloc}/robots.txt"
    try:
        r = session.get(robots, timeout=5)
    except Exception:
        return False, "Could not read robots.txt, so the page was not fetched (be conservative)."
    if r.status_code >= 500:
        return False, "robots.txt returned a server error; treating the site as disallowed."
    if r.status_code != 200:
        return True, "No robots.txt restrictions found."
    rp = robotparser.RobotFileParser()
    rp.parse(r.text.splitlines())
    if rp.can_fetch(UA, url):
        return True, "Allowed by robots.txt."
    return False, "robots.txt does not allow automated access to this page."


def parse_html(html: str) -> dict:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.get_text(" ", strip=True) if soup.title else "") or "(no title)"
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "iframe", "svg"]):
        tag.decompose()
    headings = [h.get_text(" ", strip=True) for h in soup.find_all(["h1", "h2", "h3"]) if h.get_text(strip=True)]
    root = soup.find("article") or soup.find("main") or soup.body or soup
    blocks = [b.get_text(" ", strip=True) for b in root.find_all(["p", "li", "h1", "h2", "h3", "blockquote"])]
    text = "\n".join(b for b in blocks if len(b) > 1)
    return {"title": title, "headings": headings, "text": text}


def fetch_page(url: str, timeout: int = 10, respect_robots: bool = True) -> dict:
    import requests
    current = validate_url(url)
    s = requests.Session()
    s.headers["User-Agent"] = UA
    robots_msg, hops = "robots.txt check skipped", 0
    while True:
        _rate_limit(urlparse(current).hostname)
        if respect_robots:
            ok, robots_msg = robots_allowed(current, s)
            if not ok:
                raise ScrapeError(robots_msg)
        try:
            r = s.get(current, timeout=timeout, stream=True, allow_redirects=False)
        except requests.exceptions.Timeout:
            raise ScrapeError(f"The server did not respond within {timeout} seconds.")
        except requests.exceptions.SSLError:
            raise ScrapeError("Secure connection (SSL) failed for this site.")
        except requests.exceptions.ConnectionError:
            raise ScrapeError("Could not connect. Check the URL and your internet connection.")
        except requests.exceptions.RequestException as e:
            raise ScrapeError(f"Request failed: {type(e).__name__}")
        if r.status_code in (301, 302, 303, 307, 308):
            hops += 1
            loc = r.headers.get("Location")
            if hops > 5 or not loc:
                raise ScrapeError("Too many redirects.")
            current = validate_url(urljoin(current, loc))  # re-validate every hop
            continue
        break
    if r.status_code in (401, 402, 403):
        raise ScrapeError(f"The site refused access (HTTP {r.status_code}); it needs a login/payment or blocks bots. This tool does not bypass that.")
    if r.status_code == 404:
        raise ScrapeError("Page not found (HTTP 404).")
    if r.status_code == 429:
        raise ScrapeError("The site is rate-limiting requests (HTTP 429). Wait a few minutes and try again.")
    if r.status_code >= 400:
        raise ScrapeError(f"The server returned an error (HTTP {r.status_code}).")
    ctype = r.headers.get("Content-Type", "").lower()
    if "text/html" not in ctype and "text/plain" not in ctype and "application/xhtml" not in ctype:
        raise ScrapeError(f"Unsupported content type '{ctype or 'unknown'}'. Only HTML and plain-text pages are supported.")
    data, truncated = b"", False
    for chunk in r.iter_content(65536):
        data += chunk
        if len(data) > MAX_BYTES:
            data, truncated = data[:MAX_BYTES], True
            break
    enc = r.encoding if "charset" in ctype and r.encoding else "utf-8"
    html = data.decode(enc, errors="replace")
    if "text/plain" in ctype:
        res = {"title": "(plain text)", "headings": [], "text": html.strip()}
    else:
        res = parse_html(html)
        if "captcha" in html[:30000].lower() and len(res["text"]) < 500:
            raise ScrapeError("This looks like a CAPTCHA / bot-check page. It will not be bypassed.")
    if len(res["text"]) < 50:
        raise ScrapeError("Very little readable text was found (the page may need JavaScript or a login).")
    res.update(url=current, fetched=time.strftime("%Y-%m-%d %H:%M"), robots=robots_msg, truncated=truncated,
               status=r.status_code)
    return res


def clean_tokens(text: str, lowercase=True, remove_stop=True, remove_numbers=True) -> list[str]:
    toks = content_tokens(text) if remove_stop else tokenize(text)
    if not lowercase:
        return toks
    return [t for t in toks if not (remove_numbers and t.isdigit())]


def analyze_text(text: str, engine: str = "vader") -> dict:
    """Word/sentence counts, keywords and sentence-level sentiment of arbitrary text."""
    from .languages import detect_language
    from .sentiment import analyze_texts
    from .topics import corpus_top_terms, word_freq
    sents = split_sentences(text)
    toks = tokenize(text)
    out = {"words": len(toks), "sentences": len(sents), "unique_words": len(set(toks)),
           "top_words": word_freq([text], 15), "keywords": corpus_top_terms(sents, 15) if len(sents) > 1 else pd.DataFrame()}
    codes = [detect_language(s) for s in sents[:300]]
    res, notes = analyze_texts(sents[:300], codes, None, engine)
    df = pd.DataFrame({"sentence": sents[:300], "language": codes, "sentiment": [r.label for r in res],
                       "score": [r.score for r in res], "engine": [r.engine for r in res]})
    out.update(sentences_df=df, notes=notes, sentiment_counts=df["sentiment"].value_counts().to_dict(),
               avg_score=float(df["score"].dropna().mean()) if df["score"].notna().any() else None,
               analysed_sentences=len(df))
    return out
