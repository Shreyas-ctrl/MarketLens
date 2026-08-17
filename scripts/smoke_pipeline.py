"""Quick end-to-end smoke check of the data + analysis pipeline (run manually)."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from marketlens.data import load_instrument
from marketlens.analysis.indicators import compute_indicators
from marketlens.analysis.regimes import classify_regime, regime_summary
from marketlens.analysis.statistics import instrument_statistics

res = load_instrument("SPY", "2023-01-01", None)
print("source:", res.source, "| rows:", len(res.frame))
print("range:", res.frame.index.min().date(), "->", res.frame.index.max().date())
frame = res.frame

ind = compute_indicators(frame)
print("indicators:", list(ind.columns))

stats = instrument_statistics(frame)
for k, v in stats.items():
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

labels = classify_regime(frame)
print("regime counts:\n", labels.value_counts())
print("regime summary:\n", regime_summary(labels, frame["close"].pct_change().dropna()).to_string())

from marketlens.analysis.strategies import sma_crossover
from marketlens.analysis.backtest import run_backtest

pos = sma_crossover(frame)
bt = run_backtest(frame, pos, cost_bps=5.0)
for k, v in bt.metrics.items():
    print(f"  bt {k}: {v:.4f}" if isinstance(v, float) else f"  bt {k}: {v}")

from marketlens.news.sample_news import sample_news_for
from marketlens.sentiment import sentiment_vs_forward_return

news = sample_news_for(instrument="SPY")
print("news rows:", len(news))
rel = sentiment_vs_forward_return(news, frame, 5)
print("sentiment study:\n", rel.to_string())
print("SMOKE OK")
