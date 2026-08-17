"""Lightweight, deterministic news-sentiment analysis.

The core classifier is a **rule-based lexicon** approach: each headline is
tokenised, matched against a small curated financial vocabulary, and scored by
adding the word weights. It needs no API, no LLM, is fully reproducible, and is
easy to explain in an interview.

A small, optional LLM labeler is available behind a config flag but the app
never depends on it. Anything produced by the LLM is clearly labelled
"AI-generated (for illustration only)" in the UI.

Important: sentiment here describes *language in headlines*, not truth about
the market. We report observable relationships between headline sentiment and
following returns as historical observations only - never as causation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

POSITIVE_WORDS = {
    "rally": 1.0, "rallies": 1.0, "surge": 1.0, "surges": 1.0, "surged": 1.0,
    "gain": 1.0, "gains": 1.0, "gained": 1.0, "climb": 1.0, "climbs": 1.0,
    "climbed": 1.0, "rise": 1.0, "rises": 1.0, "rose": 1.0, "record": 1.0,
    "strong": 1.0, "beat": 1.0, "beats": 1.0, "growth": 1.0, "recovery": 1.0,
    "recover": 1.0, "upgrade": 1.0, "upgrades": 1.0, "positive": 1.0,
    "optimism": 1.0, "optimistic": 1.0, "rebound": 1.0, "rebounds": 1.0,
    "jumps": 1.0, "jumped": 1.0, "soars": 1.0, "soared": 1.0, "outperform": 1.0,
    "buy": 1.0, "bullish": 1.0, "boost": 1.0, "boosted": 1.0,
    "buyers": 1.0, "support": 1.0, "demand": 1.0, "expands": 1.0, "expanded": 1.0,
}

NEGATIVE_WORDS = {
    "fall": -1.0, "falls": -1.0, "fell": -1.0, "drop": -1.0, "drops": -1.0,
    "dropped": -1.0, "plunge": -1.0, "plunges": -1.0, "plunged": -1.0,
    "slide": -1.0, "slides": -1.0, "slid": -1.0, "slump": -1.0, "slumps": -1.0,
    "loss": -1.0, "losses": -1.0, "weak": -1.0, "weakness": -1.0, "cut": -1.0,
    "cuts": -1.0, "downgrade": -1.0, "downgrades": -1.0, "sell": -1.0,
    "selling": -1.0, "bearish": -1.0, "decline": -1.0, "declines": -1.0,
    "declined": -1.0, "tumble": -1.0, "tumbles": -1.0, "crash": -1.0,
    "crashes": -1.0, "worries": -1.0, "worried": -1.0, "fears": -1.0,
    "fear": -1.0, "underperform": -1.0, "sinks": -1.0, "sank": -1.0,
    "retreat": -1.0, "retreats": -1.0, "cautious": -1.0, "concerns": -1.0,
}

NEGATIONS = {"not", "no", "beating", "slower", "avoid", "cannot"}


def _tokenize(title: str) -> list[str]:
    return [t.strip(".,!?;:()[]\"'").lower() for t in title.split()]


def score_headline(title: str) -> float:
    """Lexicon sentiment score for a single headline (positive = bullish language)."""
    tokens = _tokenize(title)
    score = 0.0
    negate = False
    for token in tokens:
        if token in NEGATIONS:
            negate = True
            continue
        if negate:
            # flip the contribution of the next sentiment-bearing word
            if token in POSITIVE_WORDS:
                score += -POSITIVE_WORDS[token]
            elif token in NEGATIVE_WORDS:
                score += -NEGATIVE_WORDS[token]
            negate = False
            continue
        if token in POSITIVE_WORDS:
            score += POSITIVE_WORDS[token]
        elif token in NEGATIVE_WORDS:
            score += NEGATIVE_WORDS[token]
    return score


def classify_label(score: float) -> str:
    """Bucket a score into positive / neutral / negative."""
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


@dataclass
class SentimentResult:
    """One headline plus its computed sentiment."""

    date: pd.Timestamp
    instrument: str
    title: str
    score: float
    label: str


def label_dataset(headlines: pd.DataFrame) -> pd.DataFrame:
    """Score and label a dataset of headlines.

    ``headlines`` needs columns: ``date``, ``instrument``, ``title``. Returns the
    input augmented with ``sentiment_score`` and ``sentiment_label`` columns.
    """
    out = headlines.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["sentiment_score"] = out["title"].map(score_headline)
    out["sentiment_label"] = out["sentiment_score"].map(classify_label)
    return out.sort_values("date").reset_index(drop=True)


def sentiment_distribution(headlines: pd.DataFrame) -> pd.DataFrame:
    """Count and share of each sentiment bucket (summary of headlines)."""
    df = label_dataset(headlines)
    counts = (
        df.groupby("sentiment_label")
        .size()
        .reindex(["positive", "neutral", "negative"], fill_value=0)
    )
    total = counts.sum()
    return pd.DataFrame(
        {
            "label": counts.index,
            "count": counts.values,
            "pct": (counts / total).values if total else counts.values * 0,
        }
    )


def sentiment_vs_forward_return(
    headlines: pd.DataFrame, price_frame: pd.DataFrame, forward_days: int = 5
) -> pd.DataFrame:
    """Observed relationship between headline sentiment and forward returns.

    For each headline date we compute the instrument's return over the *next*
    ``forward_days`` trading days (available close to close). Grouping by
    sentiment label exposes an historical pattern such as "positive headlines
    were followed by an average +X% over the next week". This is an observation
    over this sample, never a causal claim.
    """
    df = label_dataset(headlines)
    close = price_frame["close"].sort_index()
    forward = close.shift(-forward_days) / close - 1.0
    df["forward_return"] = [
        forward.get(pd.Timestamp(d)) if pd.notna(d) else np.nan
        for d in df["date"]
    ]
    df["forward_return"] = df["forward_return"].astype(float)
    grouped = (
        df.dropna(subset=["forward_return"])
        .groupby("sentiment_label")["forward_return"]
        .agg(["count", "mean", "median"])
        .reindex(["positive", "neutral", "negative"])
    )
    return grouped.reset_index().rename(columns={"sentiment_label": "label"})


def sentiment_correlation(headlines: pd.DataFrame, price_frame: pd.DataFrame) -> float:
    """Pearson correlation between headline sentiment score and forward return."""
    df = label_dataset(headlines)
    close = price_frame["close"].sort_index()
    forward = close.shift(-5) / close - 1.0
    df["forward_return"] = [
        forward.get(pd.Timestamp(d)) if pd.notna(d) else np.nan
        for d in df["date"]
    ]
    pair = df[["sentiment_score", "forward_return"]].dropna().astype(float)
    if len(pair) < 3:
        return float("nan")
    return float(np.corrcoef(pair["sentiment_score"], pair["forward_return"])[0, 1])