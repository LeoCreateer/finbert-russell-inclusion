"""Daily prices (Yahoo Finance) and market-adjusted abnormal returns vs IWM.

Event time t counts trading days relative to the effective date E (t = 0 is the
last close before the stock enters the index). FTSE Russell posts lists after
the US close, so a list dated d is first traded on the next session.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

BENCH = "IWM"
CACHE = Path(__file__).resolve().parent.parent / "data" / "prices"


def download(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Adjusted close and dollar volume, columns MultiIndex (field, ticker)."""
    tickers = sorted(set(tickers) | {BENCH})
    frames = []
    for i in range(0, len(tickers), 100):
        d = yf.download(tickers[i:i + 100], start=start, end=end, auto_adjust=True,
                        progress=False, threads=True, group_by="column")
        frames.append(d[["Close", "Volume"]])
    return pd.concat(frames, axis=1)


def event_panel(px: pd.DataFrame, adds: pd.DataFrame, rank_day: str, effective: str,
                pre: int = 60, post: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (paths, metrics).

    paths: long frame event-time t, ticker, ar, car (CAR cumulated from rank day + 1).
    metrics: per-ticker CARs over the study windows plus pre-event controls.
    """
    close = px["Close"].dropna(how="all")
    vol = px["Volume"]
    ret = close.pct_change(fill_method=None)
    ar = ret.sub(ret[BENCH], axis=0)
    days = close.index
    eff = pd.Timestamp(effective)
    # A live event's recon day can be in the future: extend the clock with business days.
    clock = days.append(pd.bdate_range(days[-1] + pd.Timedelta(days=1), eff)) if eff > days[-1] else days
    e_i = clock.get_loc(clock[clock <= eff][-1])
    r_i = days.get_loc(days[days <= pd.Timestamp(rank_day)][-1])
    last_i = min(len(days) - 1, e_i + post)

    paths, rows = [], []
    for rec in adds.to_dict("records"):
        tk = rec["ticker"]
        if tk not in close.columns or close[tk].iloc[r_i + 1:min(e_i, last_i) + 1].notna().sum() < 5:
            rows.append({"ticker": tk, "has_prices": False})
            continue
        a_i = int(np.searchsorted(days, pd.Timestamp(rec["announced"]), side="right"))  # first session after list
        s = ar[tk].iloc[r_i + 1:last_i + 1].fillna(0.0)
        car = s.cumsum()
        t = np.arange(r_i + 1, last_i + 1) - e_i
        paths.append(pd.DataFrame({"ticker": tk, "t": t, "date": s.index, "ar": s.values, "car": car.values}))

        def window(i0, i1):  # CAR over sessions [i0, i1], NaN if not yet observed
            if i1 > len(days) - 1:
                return np.nan
            return ar[tk].iloc[i0:i1 + 1].fillna(0).sum()

        pre_px = close[tk].iloc[max(0, r_i - pre):r_i + 1].dropna()
        dv = (close[tk] * vol[tk]).iloc[max(0, r_i - 20):r_i + 1].mean()
        rows.append({
            "ticker": tk, "has_prices": True,
            "announce_t": a_i - e_i,
            "car_pre": window(r_i + 1, a_i - 1),        # rank day -> list publication (anticipation)
            "car_ann": window(a_i, e_i),                 # list publication -> recon day (inclusion run-up)
            "car_d1": window(a_i, a_i),                  # first session after the list
            "car_to_date": window(a_i, last_i),          # list publication -> latest close (live tracking)
            "car_post20": window(e_i + 1, e_i + 20),     # post-inclusion (reversal)
            "car_post60": window(e_i + 1, e_i + 60),
            "mom": pre_px.iloc[-1] / pre_px.iloc[0] - 1 if len(pre_px) > 20 else np.nan,
            "log_dvol": np.log(dv) if dv and dv > 0 else np.nan,
            "price": close[tk].iloc[r_i] if not np.isnan(close[tk].iloc[r_i]) else close[tk].dropna().iloc[0],
            "last_t": last_i - e_i,
        })
    return (pd.concat(paths, ignore_index=True) if paths else pd.DataFrame()), pd.DataFrame(rows)
