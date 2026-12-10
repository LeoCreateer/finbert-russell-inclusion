# FinBERT sentiment and the Russell inclusion effect

Does the tone of a company's news before it is announced as a Russell 3000 addition predict how its stock trades around the reconstitution? This repo tests that on real data and runs a live panel for tracking each reconstitution as it happens.

**Live panel: https://leocreateer.github.io/finbert-russell-inclusion/**

![Mean CAR paths](results/car_paths.png)

## Data (all real, nothing simulated)

| Piece | Source |
|---|---|
| Index additions | Official FTSE Russell *Russell 3000 Additions* PDFs: the preliminary list and every weekly update, for June 2025, June 2026 and December 2026. A stock's announcement date is the first list it appears on. |
| Prices | Daily adjusted closes from Yahoo Finance (`yfinance`). Benchmark: iShares Russell 2000 ETF (IWM). |
| News | Google News search, exact company-name query, headlines published in the **90 days before** the stock first appeared on a list (so no headline reports the addition itself). 12,128 headlines in total. |
| Sentiment | [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert). Headline score = P(positive) − P(negative). Stock score = mean over its headlines. |

## Method

* **Event clock.** t = 0 is recon day, the last close before the stock enters the index (4th Friday of June, 2nd Friday of December). FTSE Russell posts lists after the close, so the first session after a list date is the first reaction day.
* **Abnormal return.** AR = stock return − IWM return; CARs are sums of ARs.
* **Windows.** Rank day → list (anticipation), first session after the list, list → recon day (index-demand run-up), recon +1 → +20 and +60 (reversal).
* **Sentiment groups.** Terciles of FinBERT score within each event, plus a separate "No news" group.
* **Regressions.** CAR on sentiment with event fixed effects and controls for log(1 + headline count), log 20-day dollar volume and 60-day momentum before rank day. HC1 standard errors, CARs winsorized at 1/99. Robustness check: sentiment from only the headlines that name the company in the title (66% of them).


Completed events: 2025-06, 2026-06. Stocks with prices: 423 (377 with ≥1 pre-announcement headline, 7,429 headlines).

Abnormal return = stock return − IWM return. Cells: mean CAR (t-stat).

## 1. Inclusion effect, all additions

| event   |   n | Rank day → list   | List day +1    | List → recon day   | Recon +1 → +20   | Recon +1 → +60   |
|:--------|----:|:------------------|:---------------|:-------------------|:-----------------|:-----------------|
| 2025-06 | 207 | +2.97% (1.89)     | -0.76% (-1.82) | -5.02% (-3.68)     | +3.90% (3.32)    | +6.89% (2.76)    |
| 2026-06 | 216 | +0.93% (0.53)     | -0.99% (-2.52) | -6.65% (-4.10)     | -7.41% (-5.55)   | +0.28% (0.12)    |
| Pooled  | 423 | +1.93% (1.63)     | -0.88% (-3.06) | -5.85% (-5.51)     | -1.88% (-2.01)   | +3.51% (2.07)    |

## 2. CAR by pre-announcement FinBERT sentiment tercile (pooled)

| bucket              |   n | mean FinBERT   | Rank day → list   | List day +1    | List → recon day   | Recon +1 → +20   | Recon +1 → +60   |
|:--------------------|----:|:---------------|:------------------|:---------------|:-------------------|:-----------------|:-----------------|
| Negative            | 126 | -0.114         | +5.09% (2.33)     | -1.30% (-2.34) | -4.80% (-2.57)     | -1.31% (-0.75)   | +5.27% (1.65)    |
| Middle              | 125 | +0.133         | -0.39% (-0.18)    | -0.27% (-0.51) | -6.81% (-3.25)     | -0.37% (-0.20)   | +7.00% (2.19)    |
| Positive            | 126 | +0.417         | +3.39% (1.40)     | -0.58% (-1.06) | -5.87% (-2.96)     | -5.23% (-3.16)   | +0.97% (0.31)    |
| No news             |  46 | –              | -4.44% (-2.63)    | -2.19% (-4.75) | -6.09% (-2.15)     | +1.67% (0.78)    | -3.80% (-0.85)   |
| Positive − Negative | 252 |                | -1.70% (-0.52)    | +0.71% (0.91)  | -1.07% (-0.39)     | -3.93% (-1.63)   | -4.29% (-0.97)   |

## 3. CAR on FinBERT sentiment (event FE, HC1 SEs, CARs winsorized 1/99)

Controls: log(1 + headline count), log 20-day dollar volume before rank day, 60-day momentum before rank day.

| dependent        | sentiment measure   |   β sentiment |     t |     p | β log(1+news)   |   N |    R² |
|:-----------------|:--------------------|--------------:|------:|------:|:----------------|----:|------:|
| List → recon day | all headlines       |       -0.0034 | -0.1  | 0.92  | +0.0005 (0.05)  | 367 | 0.031 |
| Recon +1 → +20   | all headlines       |       -0.0484 | -1.61 | 0.107 | -0.0134 (-1.49) | 367 | 0.103 |
| Recon +1 → +60   | all headlines       |        0.0069 |  0.12 | 0.901 | +0.0107 (0.67)  | 367 | 0.039 |
| List → recon day | name in title       |        0.0384 |  1.08 | 0.28  | -0.0042 (-0.37) | 306 | 0.041 |
| Recon +1 → +20   | name in title       |       -0.0213 | -0.7  | 0.484 | -0.0104 (-1.07) | 306 | 0.098 |

## What it says

1. **No inclusion run-up, in fact the opposite.** In both completed June events, additions *underperformed* IWM between the list and recon day (pooled −5.9%, t = −5.5; 62% of names negative in 2026). The classic price-pressure premium appears fully anticipated: stocks that cross the size cutoff are identifiable from public market caps on rank day, and they tend to have run up before it.
2. **Pre-announcement FinBERT tone does not predict the run-up.** The coefficient on sentiment is ≈ 0 (t = −0.1). The name-in-title measure is also insignificant.
3. **Weak evidence that positive-tone names give back more after inclusion.** The top tercile lost 5.2% over recon +1 → +20 (t = −3.2) against −1.3% for the bottom tercile. The regression slope is negative (t = −1.6) but not significant at 5%.
4. **News coverage itself matters more than tone.** Names with no headlines at all drifted down before the list (−4.4%, t = −2.6) and had the worst first-day reaction (−2.2%, t = −4.8).

Two events give a small sample (N ≈ 370 with news), and the two Junes behaved very differently after recon (+3.9% vs −7.4%). These are descriptive results, not a trading strategy.

## Caveats

* **Survivorship.** 29 of 573 stock-events have no Yahoo price history (delisted or acquired since) and are dropped.
* **Name matching.** Exact-name search avoids most ticker collisions, but generic names can still pull in unrelated stories. The name-in-title robustness check addresses this.
* **Market-adjusted, not market-model.** Many additions are recent IPOs without enough history to estimate betas.
* **Licensing.** FTSE Russell lists are LSEG data, so the PDFs are downloaded at run time and are not stored in this repo.

## Live panel

`docs/` is a static page (no frameworks) served by GitHub Pages. A GitHub Action (`.github/workflows/refresh.yml`) runs every weekday after the US close: it pulls new prices, recomputes every CAR and commits fresh `docs/data/dashboard.json`. Pick an event, compare the sentiment groups in event time, and click any stock to overlay its own CAR path and read the headlines FinBERT scored.

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m frs.pipeline      # lists -> headlines -> FinBERT -> prices  (~10 min, cached after the first run)
python -m frs.analysis      # tables + figure in results/
python -m frs.dashboard     # docs/data/dashboard.json
python -m http.server -d docs 8000
```

To add a new reconstitution, append an `Event` to `frs/events.py` with its rank day, effective date and list dates.

```
frs/events.py      FTSE Russell list download + parsing, event calendar
frs/news.py        headline collection and company-name matching
frs/sentiment.py   FinBERT scoring and per-stock aggregation
frs/prices.py      prices, abnormal returns, event-time CAR paths
frs/analysis.py    tables, regressions, figure
frs/dashboard.py   JSON export for the panel
```

*Research project, not investment advice.*
