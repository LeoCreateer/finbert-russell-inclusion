"""Russell 3000 reconstitution events and their official FTSE Russell addition lists.

Each event lists every published version of the additions PDF (preliminary list
plus the weekly updates). A stock's announcement date is the first list it
appears on, so late adds (IPOs, corrections) get their own date.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pdfplumber
import requests

LSEG = "https://www.lseg.com/content/dam/ftse-russell/en_us/documents/other"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131 Safari/537.36"}
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


@dataclass(frozen=True)
class Event:
    key: str
    label: str
    rank_day: str        # market caps measured
    effective: str       # changes take effect after this day's close ("recon day", day 0)
    list_dates: tuple = field(default_factory=tuple)  # yyyymmdd of each additions PDF, oldest first


EVENTS = [
    Event("2025-06", "June 2025", "2025-04-30", "2025-06-27",
          ("20250523", "20250530", "20250606", "20250613", "20250620")),
    Event("2026-06", "June 2026", "2026-04-30", "2026-06-26",
          ("20260522", "20260529", "20260605", "20260612")),
    Event("2026-12", "December 2026", "2026-10-30", "2026-12-11",
          ("20261113", "20261120", "20261127", "20261204")),
]
EVENTS_BY_KEY = {e.key: e for e in EVENTS}

ROW = re.compile(r"^(?P<name>.+?)\s+(?P<sym>[A-Z][A-Z0-9.\-]{0,6})\s+(?P<ind>"
                 r"Basic Materials|Consumer Discretionary|Consumer Staples|Energy|Financials|"
                 r"Health Care|Industrials|Real Estate|Technology|Telecommunications|Utilities)$")


def _pdf(date: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"ru3000-additions-{date}.pdf"
    if not path.exists():
        r = requests.get(f"{LSEG}/ru3000-additions-{date}.pdf", headers=UA, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def parse_list(date: str) -> pd.DataFrame:
    rows = []
    with pdfplumber.open(_pdf(date)) as pdf:
        for page in pdf.pages:
            for line in (page.extract_text() or "").splitlines():
                m = ROW.match(line.strip())
                if m:
                    rows.append(m.groupdict())
    df = pd.DataFrame(rows).rename(columns={"sym": "ticker", "ind": "industry"})
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B (Yahoo style)
    return df


def additions(event: Event) -> pd.DataFrame:
    """Final additions for an event, with the date each was first announced."""
    first_seen: dict[str, dict] = {}
    final = None
    for d in event.list_dates:
        df = parse_list(d)
        for rec in df.to_dict("records"):
            first_seen.setdefault(rec["ticker"], {**rec, "announced": pd.Timestamp(d)})
        final = set(df["ticker"])
    out = pd.DataFrame([v for k, v in first_seen.items() if k in final])
    out["event"] = event.key
    return out.sort_values("ticker").reset_index(drop=True)
