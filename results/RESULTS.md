# Results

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
