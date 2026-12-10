"""FinBERT (ProsusAI/finbert) headline scoring.

score = P(positive) - P(negative), in [-1, 1]. A stock's sentiment is the mean
score of its headlines in the pre-announcement window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MODEL = "ProsusAI/finbert"


def score_texts(texts: list[str], batch_size: int = 32) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    device = "cpu"  # MPS can hang on some macOS builds; CPU is fast enough for headlines
    model.to(device)
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]

    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            probs.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
    p = np.vstack(probs) if probs else np.zeros((0, len(labels)))
    out = pd.DataFrame(p, columns=[f"p_{l}" for l in labels])
    out["score"] = out["p_positive"] - out["p_negative"]
    out["label"] = np.array(labels)[p.argmax(1)] if len(p) else []
    return out


def score_headlines(news: pd.DataFrame) -> pd.DataFrame:
    if news.empty:
        return news.assign(p_positive=[], p_negative=[], p_neutral=[], score=[], label=[])
    s = score_texts(news["title"].tolist())
    return pd.concat([news.reset_index(drop=True), s], axis=1)


def aggregate(scored: pd.DataFrame) -> pd.DataFrame:
    """Per (event, ticker): mean score over all headlines and over title-matched ones."""
    g = scored.groupby(["event", "ticker"])
    agg = g.agg(n_news=("score", "size"), sent=("score", "mean"),
                share_pos=("label", lambda x: (x == "positive").mean()),
                share_neg=("label", lambda x: (x == "negative").mean()))
    t = scored[scored["in_title"]].groupby(["event", "ticker"]).agg(n_news_title=("score", "size"),
                                                                     sent_title=("score", "mean"))
    return agg.join(t, how="left").reset_index()
