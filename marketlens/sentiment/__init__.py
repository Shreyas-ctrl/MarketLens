"""Sentiment subpackage: lexicon classifier plus optional (OFF) LLM labeler."""

from .sentiment import (
    POSITIVE_WORDS,
    NEGATIVE_WORDS,
    classify_label,
    label_dataset,
    score_headline,
    sentiment_correlation,
    sentiment_distribution,
    sentiment_vs_forward_return,
)

__all__ = [
    "POSITIVE_WORDS",
    "NEGATIVE_WORDS",
    "classify_label",
    "label_dataset",
    "score_headline",
    "sentiment_correlation",
    "sentiment_distribution",
    "sentiment_vs_forward_return",
]