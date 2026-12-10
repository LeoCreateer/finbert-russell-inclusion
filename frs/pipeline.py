"""End-to-end build.

    python -m frs.pipeline            # lists -> news -> FinBERT -> prices -> processed data
    python -m frs.pipeline --prices   # refresh prices only (reuses stored sentiment); used by the daily Action
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import events, news, prices, sentiment

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
NEWS_DAYS = 90  # sentiment window: headlines published in the 90 days before the stock's list date


def news_window(rec) -> tuple[str, str]:
    a = pd.Timestamp(rec["announced"])
    return (a - pd.Timedelta(days=NEWS_DAYS)).date().isoformat(), a.date().isoformat()


def build_lists() -> pd.DataFrame:
    adds = pd.concat([events.additions(e) for e in events.EVENTS], ignore_index=True)
    PROC.mkdir(parents=True, exist_ok=True)
    adds.to_csv(PROC / "additions.csv", index=False)
    return adds


def build_sentiment(adds: pd.DataFrame) -> pd.DataFrame:
    print(f"news: {len(adds)} stock-events")
    hl = news.collect(adds, news_window)
    print(f"news: {len(hl)} headlines; scoring with FinBERT")
    scored = sentiment.score_headlines(hl)
    scored.to_csv(PROC / "headlines_scored.csv", index=False)
    agg = sentiment.aggregate(scored)
    agg.to_csv(PROC / "sentiment.csv", index=False)
    return agg


def build_prices(adds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_paths, all_metrics = [], []
    for ev in events.EVENTS:
        a = adds[adds["event"] == ev.key]
        start = (pd.Timestamp(ev.rank_day) - pd.Timedelta(days=120)).date().isoformat()
        end = (pd.Timestamp(ev.effective) + pd.Timedelta(days=100)).date().isoformat()
        print(f"prices: {ev.key} ({len(a)} tickers)")
        px = prices.download(a["ticker"].tolist(), start, end)
        paths, metrics = prices.event_panel(px, a, ev.rank_day, ev.effective)
        all_paths.append(paths.assign(event=ev.key))
        all_metrics.append(metrics.assign(event=ev.key))
    paths = pd.concat(all_paths, ignore_index=True)
    metrics = pd.concat(all_metrics, ignore_index=True)
    paths.to_csv(PROC / "car_paths.csv", index=False)
    return paths, metrics


def merge(adds, sent, metrics) -> pd.DataFrame:
    df = adds.merge(metrics, on=["event", "ticker"], how="left").merge(sent, on=["event", "ticker"], how="left")
    df["n_news"] = df["n_news"].fillna(0).astype(int)
    df["n_news_title"] = df["n_news_title"].fillna(0).astype(int)
    df.to_csv(PROC / "stocks.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices", action="store_true", help="refresh prices only")
    args = ap.parse_args()
    if args.prices:
        adds = pd.read_csv(PROC / "additions.csv", parse_dates=["announced"])
        sent = pd.read_csv(PROC / "sentiment.csv")
    else:
        adds = build_lists()
        sent = build_sentiment(adds)
    _, metrics = build_prices(adds)
    df = merge(adds, sent, metrics)
    print(f"done: {len(df)} stock-events, {df['has_prices'].sum()} with prices, {(df['n_news'] > 0).sum()} with news")


if __name__ == "__main__":
    main()
