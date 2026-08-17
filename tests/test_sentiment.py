"""Tests for the lexicon-based sentiment classifier and the news study."""

import pandas as pd
import pytest

from marketlens.sentiment.sentiment import (
    classify_label,
    label_dataset,
    score_headline,
    sentiment_distribution,
    sentiment_vs_forward_return,
)
from tests._fixtures import make_prices


def test_score_positive_headline():
    assert score_headline("Stocks rally to record high") > 0
    assert score_headline("Earnings beat estimates, outlook positive") > 0


def test_score_negative_headline():
    assert score_headline("Stocks plunge on fears") < 0
    assert score_headline("Losses deepen, sell-off continues") < 0


def test_score_neutral_headline():
    assert score_headline("Markets open steady on Monday") == 0


def test_classify_label_boundaries():
    assert classify_label(2.0) == "positive"
    assert classify_label(0.0) == "neutral"
    assert classify_label(-1.0) == "negative"


def test_label_dataset_adds_columns():
    news = pd.DataFrame(
        {
            "date": ["2023-01-02", "2023-01-03", "2023-01-04"],
            "instrument": ["SPY", "SPY", "SPY"],
            "title": [
                "Stocks rally to record high",
                "Flat session with no clear direction",
                "Market plunges, investors worried",
            ],
        }
    )
    out = label_dataset(news)
    assert {"sentiment_score", "sentiment_label"} <= set(out.columns)
    assert out["sentiment_label"].tolist() == ["positive", "neutral", "negative"]


def test_sentiment_distribution_sums_to_headlines():
    news = pd.DataFrame(
        {
            "date": ["2023-01-02", "2023-01-03", "2023-01-04"],
            "instrument": ["SPY"] * 3,
            "title": [
                "Rally continues, strong gains",
                "Flat day, mixed signals",
                "Weak guidance cuts losses forecast",
            ],
        }
    )
    dist = sentiment_distribution(news)
    assert dist["count"].sum() == 3
    assert dist["pct"].sum() == pytest.approx(1.0)


def test_sentiment_vs_forward_return_study():
    frame = make_prices(n=80, seed=21)
    news = pd.DataFrame(
        {
            "date": frame.index[10:30],
            "instrument": ["SPY"] * 20,
            "title": ["Rally to record high"] * 20,
        }
    )
    rel = sentiment_vs_forward_return(news, frame, forward_days=5)
    assert set(rel.columns) >= {"label", "count", "mean", "median"}
    assert rel["label"].isin(["positive", "neutral", "negative"]).all()
    # All headlines are strongly positive -> only the positive bucket survives.
    assert rel.loc[rel["label"] == "positive", "count"].sum() >= 10