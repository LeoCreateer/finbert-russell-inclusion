"""Dated news headlines per company from the Google News RSS search feed.

The query is the company's cleaned legal name in quotes, bounded by a date range.
A headline is kept only if it names the company (or its ticker in an exchange
tag like "NASDAQ: ABCD"), which removes most false matches on short tickers.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

CACHE = Path(__file__).resolve().parent.parent / "data" / "news_cache"
SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
# SEC asks automated clients to identify themselves; set SEC_USER_AGENT to your own "name email".
import os
SEC_UA = {"User-Agent": os.environ.get("SEC_USER_AGENT", "finbert-russell-research research@example.org")}

SUFFIX = re.compile(r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|l\.p|sa|nv|n\.v|ag|"
                    r"holdings?|group|hldgs|the|adr|ads|class [a-z]|cl [a-z]|\([a-z]\)|/[a-z]{2}/?|de|md|new)\b\.?",
                    re.I)


def clean_name(name: str) -> str:
    n = re.sub(r"\(.*?\)", " ", name)
    n = re.sub(r"\.com\b", "", n, flags=re.I)
    n = re.sub(r"[,.]", " ", n)
    n = SUFFIX.sub(" ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n.title() if n.isupper() else n


def sec_names() -> dict[str, str]:
    path = CACHE.parent / "sec_company_tickers.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(SEC_TICKERS, headers=SEC_UA, timeout=60)
        r.raise_for_status()
        path.write_text(r.text)
    data = json.loads(path.read_text())
    return {v["ticker"].replace(".", "-"): v["title"] for v in data.values()}


def _fetch(query: str, start: str, end: str) -> list[dict]:
    q = f'{query} after:{start} before:{end}'
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    for attempt in range(4):
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        if r.status_code == 200:
            break
        time.sleep(5 * (attempt + 1))
    else:
        r.raise_for_status()
    root = ET.fromstring(r.content)
    out = []
    for item in root.findall(".//item"):
        title = item.findtext("title") or ""
        src = item.findtext("source") or ""
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3]
        out.append({"date": parsedate_to_datetime(item.findtext("pubDate")).date().isoformat(),
                    "title": title.strip(), "source": src})
    return out


def headlines(ticker: str, names: list[str], start: str, end: str) -> list[dict]:
    """Headlines from an exact-name search, published in [start, end).

    Every result of the quoted-name query is kept (Google matched the name in the
    article); `in_title` flags headlines that name the company or its exchange tag.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{ticker}_{start}_{end}.json"
    if path.exists():
        return json.loads(path.read_text())
    cnames = list(dict.fromkeys(c for c in (clean_name(n) for n in names) if len(c) >= 3))
    query = " OR ".join(f'"{c}"' for c in cnames)
    if all(len(c) < 5 for c in cnames):  # short names are ambiguous: also require the ticker
        query = f"({query}) {ticker}"
    tag = re.compile(rf"(nasdaq|nyse|amex|nyse american|otc|ticker)\s*:\s*{re.escape(ticker)}\b|\${re.escape(ticker)}\b", re.I)
    keep, seen = [], set()
    for it in _fetch(query, start, end):
        t = it["title"]
        if not (start <= it["date"] < end) or t.lower() in seen:
            continue
        seen.add(t.lower())
        it["in_title"] = bool(tag.search(t) or any(c.lower() in t.lower() for c in cnames))
        keep.append(it)
    path.write_text(json.dumps(keep))
    time.sleep(0.4)
    return keep


def collect(adds: pd.DataFrame, windows, workers: int = 4) -> pd.DataFrame:
    """adds: ticker, name, event. windows(rec) -> (start, end) dates as yyyy-mm-dd. Returns one row per headline."""
    names = sec_names()
    jobs = []
    for rec in adds.to_dict("records"):
        start, end = windows(rec)
        nms = [rec["name"]] + ([names[rec["ticker"]]] if rec["ticker"] in names else [])
        jobs.append((rec["event"], rec["ticker"], nms, start, end))

    def run(job):
        ev, tk, nm, s, e = job
        try:
            return [{"event": ev, "ticker": tk, **h} for h in headlines(tk, nm, s, e)]
        except Exception as exc:  # network hiccup: skip, it will be retried next run (no cache written)
            print(f"  news fail {tk}: {exc}")
            return []

    with ThreadPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(run, jobs) for r in batch]
    return pd.DataFrame(rows, columns=["event", "ticker", "date", "title", "source", "in_title"])
