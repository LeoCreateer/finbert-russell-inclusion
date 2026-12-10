"""Event study and cross-sectional tests.

    python -m frs.analysis

Completed events only (the post-inclusion window must be observed). Outputs go
to results/: summary tables (CSV + Markdown) and two figures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .events import EVENTS

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results"
WINDOWS = {"car_pre": "Rank day → list", "car_d1": "List day +1", "car_ann": "List → recon day",
           "car_post20": "Recon +1 → +20", "car_post60": "Recon +1 → +60"}
BUCKET_ORDER = ["Negative", "Middle", "Positive", "No news"]
COLORS = {"Negative": "#ec4647", "Middle": "#8c8c8c", "Positive": "#257de0", "No news": "#666666"}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(PROC / "stocks.csv")
    paths = pd.read_csv(PROC / "car_paths.csv")
    return df, paths


def add_buckets(df: pd.DataFrame, col: str = "sent") -> pd.DataFrame:
    """Sentiment terciles within each event, among stocks with >= 1 headline."""
    df = df.copy()
    df["bucket"] = "No news"
    for ev, g in df[df[col].notna()].groupby("event"):
        q = pd.qcut(g[col].rank(method="first"), 3, labels=["Negative", "Middle", "Positive"])
        df.loc[q.index, "bucket"] = q.astype(str)
    return df


def tstat(x: pd.Series) -> tuple[float, float, int]:
    x = x.dropna()
    return x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan, len(x)


def fmt(m, t):
    return f"{m * 100:+.2f}% ({t:.2f})" if pd.notna(m) else "–"


def run():
    OUT.mkdir(exist_ok=True)
    df, paths = load()
    done = [e.key for e in EVENTS if pd.Timestamp(e.effective) + pd.Timedelta(days=95) < pd.Timestamp.today()]
    df = add_buckets(df[df["has_prices"] == True])
    study = df[df["event"].isin(done)].copy()
    study["log_news"] = np.log1p(study["n_news"])
    lines = [f"# Results\n", f"Completed events: {', '.join(done)}. Stocks with prices: {len(study)} "
             f"({(study.n_news > 0).sum()} with ≥1 pre-announcement headline, "
             f"{study.n_news.sum():,} headlines).\n",
             "Abnormal return = stock return − IWM return. Cells: mean CAR (t-stat).\n"]

    # 1. Average inclusion effect per event
    rows = []
    for ev in done + ["Pooled"]:
        g = study if ev == "Pooled" else study[study.event == ev]
        rows.append({"event": ev, "n": len(g), **{lab: fmt(*tstat(g[c])[:2]) for c, lab in WINDOWS.items()}})
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "table1_inclusion_effect.csv", index=False)
    lines += ["## 1. Inclusion effect, all additions\n", t1.to_markdown(index=False), ""]

    # 2. By sentiment bucket (pooled), and positive minus negative spread
    rows = []
    for b in BUCKET_ORDER:
        g = study[study.bucket == b]
        rows.append({"bucket": b, "n": len(g), "mean FinBERT": f"{g.sent.mean():+.3f}" if b != "No news" else "–",
                     **{lab: fmt(*tstat(g[c])[:2]) for c, lab in WINDOWS.items()}})
    pos, neg = study[study.bucket == "Positive"], study[study.bucket == "Negative"]
    spread = {"bucket": "Positive − Negative", "n": len(pos) + len(neg), "mean FinBERT": ""}
    for c, lab in WINDOWS.items():
        a, b = pos[c].dropna(), neg[c].dropna()
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        spread[lab] = fmt(a.mean() - b.mean(), (a.mean() - b.mean()) / se)
    rows.append(spread)
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "table2_by_sentiment.csv", index=False)
    lines += ["## 2. CAR by pre-announcement FinBERT sentiment tercile (pooled)\n", t2.to_markdown(index=False), ""]

    # 3. Cross-sectional regressions with event fixed effects, HC1 errors
    regs = []
    news = study[study.n_news > 0].copy()
    news["sent_title_f"] = news["sent_title"]
    specs = [("car_ann", "sent", news), ("car_post20", "sent", news), ("car_post60", "sent", news),
             ("car_ann", "sent_title_f", news[news.sent_title.notna()]),
             ("car_post20", "sent_title_f", news[news.sent_title.notna()])]
    for y, x, data in specs:
        d = data.dropna(subset=[y, x, "log_dvol", "mom"])
        d = d.assign(**{y: d[y].clip(d[y].quantile(.01), d[y].quantile(.99))})  # winsorize 1/99
        m = smf.ols(f"{y} ~ {x} + log_news + log_dvol + mom + C(event)", data=d).fit(cov_type="HC1")
        regs.append({"dependent": WINDOWS[y], "sentiment measure": "all headlines" if x == "sent" else "name in title",
                     "β sentiment": f"{m.params[x]:+.4f}", "t": f"{m.tvalues[x]:.2f}", "p": f"{m.pvalues[x]:.3f}",
                     "β log(1+news)": f"{m.params['log_news']:+.4f} ({m.tvalues['log_news']:.2f})",
                     "N": int(m.nobs), "R²": f"{m.rsquared:.3f}"})
    t3 = pd.DataFrame(regs)
    t3.to_csv(OUT / "table3_regressions.csv", index=False)
    lines += ["## 3. CAR on FinBERT sentiment (event FE, HC1 SEs, CARs winsorized 1/99)\n",
              "Controls: log(1 + headline count), log 20-day dollar volume before rank day, "
              "60-day momentum before rank day.\n", t3.to_markdown(index=False), ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # Figures
    p = paths.merge(df[["event", "ticker", "bucket"]], on=["event", "ticker"])
    p = p[p.event.isin(done)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    ax = axes[0]
    for ev, g in p.groupby("event"):
        m = g.groupby("t").car.mean() * 100
        ax.plot(m.index, m.values, lw=2, label=dict((e.key, e.label) for e in EVENTS)[ev],
                color="#257de0" if ev == done[0] else "#f47230")
    ax.set_title("Mean CAR of Russell 3000 additions vs IWM", loc="left", fontsize=11)
    ax = axes[1]
    for b in BUCKET_ORDER:
        m = p[p.bucket == b].groupby("t").car.mean() * 100
        ax.plot(m.index, m.values, lw=2, color=COLORS[b], ls=":" if b == "No news" else "-", label=b)
    ax.set_title("Mean CAR by FinBERT sentiment tercile (pooled)", loc="left", fontsize=11)
    for ax in axes:
        ax.axvline(0, color="#999", lw=1)
        ax.axhline(0, color="#ccc", lw=0.8)
        ax.set_xlabel("Trading days relative to recon day (0 = last day before entry)")
        ax.set_ylabel("Cumulative abnormal return, %")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eee")
        ax.legend(frameon=False, fontsize=9)
    fig.text(0.01, 0.01, "CAR cumulated from the session after rank day. Source: FTSE Russell lists, Yahoo Finance, "
             "Google News headlines scored by ProsusAI/finbert.", fontsize=7.5, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "car_paths.png", dpi=160)
    return study


if __name__ == "__main__":
    run()
