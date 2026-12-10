"""Export docs/data/dashboard.json for the GitHub Pages panel.

    python -m frs.dashboard
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import add_buckets
from .events import EVENTS

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
DOCS = ROOT / "docs" / "data"


def _num(x, nd=5):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def export():
    DOCS.mkdir(parents=True, exist_ok=True)
    df = add_buckets(pd.read_csv(PROC / "stocks.csv"))
    paths = pd.read_csv(PROC / "car_paths.csv", parse_dates=["date"])
    hl_path = PROC / "headlines_scored.csv"
    hl = pd.read_csv(hl_path) if hl_path.exists() else pd.DataFrame(columns=["event", "ticker"])
    last_date = paths["date"].max()

    events = []
    for e in EVENTS:
        p = paths[paths.event == e.key]
        dates = p.drop_duplicates("t").sort_values("t")
        live = pd.Timestamp(e.effective) + pd.Timedelta(days=90) > last_date
        events.append({"key": e.key, "label": e.label, "rank_day": e.rank_day, "effective": e.effective,
                       "status": "live" if live else "complete",
                       "first_list": pd.Timestamp(e.list_dates[0]).date().isoformat(),
                       "t_dates": {int(r.t): r.date.date().isoformat() for r in dates.itertuples()}})

    stocks = []
    for r in df.to_dict("records"):
        h = hl[(hl.event == r["event"]) & (hl.ticker == r["ticker"])]
        h = h.sort_values("date", ascending=False).head(8)
        p = paths[(paths.event == r["event"]) & (paths.ticker == r["ticker"])].sort_values("t")
        stocks.append({
            "event": r["event"], "ticker": r["ticker"], "name": r["name"], "industry": r["industry"],
            "announced": str(r["announced"])[:10], "bucket": r["bucket"],
            "sent": _num(r.get("sent"), 3), "n_news": int(r["n_news"]),
            "has_prices": bool(r.get("has_prices") is True or r.get("has_prices") == "True"),
            **{k: _num(r.get(k)) for k in ["car_pre", "car_d1", "car_ann", "car_post20", "car_post60", "car_to_date"]},
            "announce_t": None if pd.isna(r.get("announce_t")) else int(r["announce_t"]),
            "t0": int(p.t.iloc[0]) if len(p) else None,
            "car": [round(v * 1e4) for v in p.car] if len(p) else [],  # basis points, one per session from t0
            "headlines": [{"d": x.date, "t": x.title, "s": x.source, "f": round(x.score, 2)} for x in h.itertuples()],
        })

    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
           "last_price_date": last_date.date().isoformat(), "events": events, "stocks": stocks}
    (DOCS / "dashboard.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"dashboard.json: {len(stocks)} stocks, prices through {out['last_price_date']}")


if __name__ == "__main__":
    export()
