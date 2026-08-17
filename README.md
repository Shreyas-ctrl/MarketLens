# MarketLens — Financial Market Analytics & Strategy Simulator

A compact, reproducible research dashboard for **financial market data analysis,
pattern identification, rule-based strategy design, and honest backtesting**.

Built as a portfolio project to demonstrate the quantitative-analysis skills a
trainee market analyst / financial-market intern needs: Python + pandas/numpy,
statistics, technical analysis, market-regime detection, simulation methodology,
and communicating insights — **without** pretending to "predict the market".

---

## Problem & motivation

Live market data is noisy and non-stationary, and most "AI stock predictor"
projects make inflated claims. MarketLens instead focuses on what an analyst
actually does day-to-day:

1. Load and clean historical market data.
2. Describe behaviour: returns, volatility, drawdowns, risk-adjusted ratios.
3. Identify patterns: trend regime classification and technical indicators.
4. Design simple, explainable rules and **simulate** them against history.
5. Fold in news sentiment and surface observations — clearly labelled as
   observations, not predictions.

The goal is **credibility over complexity**: every number on screen comes from a
calculation in this repository, and every assumption is stated.

## What it demonstrates

| Skill | Where in the project |
|---|---|
| Data analysis (pandas/numpy) | `marketlens/analysis/`, `marketlens/data/loader.py` |
| Quantitative methods | returns, volatility, drawdown, Sharpe, correlations |
| Pattern / regime identification | `marketlens/analysis/regimes.py` |
| Technical analysis | `marketlens/analysis/indicators.py` |
| Strategy design + backtesting | `marketlens/analysis/strategies.py`, `backtest.py` |
| News sentiment | `marketlens/sentiment/sentiment.py` |
| Communicating insights | `marketlens/insights.py`, `app.py` |

## Architecture

```
app.py                      # Streamlit dashboard (all 8 sections + sidebar)
marketlens/
├── config.py               # one source of truth for instruments & assumptions
├── data/
│   └── loader.py           # yfinance fetch, CSV cache, graceful fallback
├── analysis/
│   ├── returns.py          # returns / volatility / drawdown / Sharpe / win rate
│   ├── indicators.py       # SMA, EMA, RSI, MACD, rolling vol, S/R
│   ├── regimes.py          # deterministic trend/range/high-vol classifier
│   ├── statistics.py       # per-instrument stats + correlation matrix
│   ├── strategies.py       # 3 rule-based strategies
│   └── backtest.py         # look-ahead-safe simulator + metrics + comparison
├── sentiment/
│   └── sentiment.py        # lexicon (deterministic) classifier, optional label
├── news/
│   └── sample_news.py      # local sample headlines (offline, illustrative)
└── insights.py             # auto-generated observations from real values
tests/                      # 59 unit tests, incl. look-ahead-bias checks
scripts/smoke_pipeline.py   # CLI smoke test of the whole pipeline
```

One concern per module; the UI (`app.py`) only orchestrates. There is **no
database, no authentication, no Docker, and no LLM in the core path.**

## Data source

* **Source:** [`yfinance`](https://github.com/ranaroussi/yfinance) — free,
  public, split/dividend-adjusted daily OHLCV.
* **Instruments:** liquid US-listed ETFs used as *proxies* (SPY, QQQ, GLD, USO).
  ETF prices are **not identical** to actual futures contracts — the UI and this
  README say so explicitly. The instruments are labelled ETFs, never claimed to
  be futures.
* **Caching:** every successful download is cached to `data/cache/{SYMBOL}.csv`.
  If the network fails, the app falls back to a recent cache and shows a
  warning; if neither exists it fails with a clear message instead of crashing.
* **News:** a small local dataset (`marketlens/news/sample_news.py`) labelled as
  *illustrative sample content*, so sentiment analysis runs fully offline.

## Methodology

### Returns & risk metrics (`returns.py`)
* Daily return: `r_t = P_t / P_{t-1} - 1`
* Cumulative return: `∏(1 + r_t) − 1`
* Annualised volatility: `std(r) × √252`
* Max drawdown: worst `P_t / max(P_≤t) − 1`
* Sharpe ratio: `mean(r − r_f)/std(r) × √252`, **risk-free rate assumed 0** (stated in UI)
* Win rate: fraction of up days (or winning trades) among non-zero observations

### Technical indicators (`indicators.py`)
* **SMA 20 / 50** — rolling mean of closing prices (trend smoothing).
* **EMA 20** — smoother that weights recent prices more heavily.
* **RSI 14** — Wilder momentum oscillator, 0–100 (overbought ≥70 / oversold ≤30 are heuristics).
* **MACD** — `EMA12 − EMA26`, its 9-day signal, and the histogram.
* **Rolling volatility** — 20-day annualised std of daily returns.
* **Support / resistance** — trailing-window min/max approximations (Donchian-style),
  clearly described as approximations.

Each indicator has a plain-English explanation in the app's expander.

### Market regimes (`regimes.py`)
A deterministic, transparent rule set (no machine learning):
1. Compute SMA20, SMA50 and 20-day rolling volatility.
2. **Trend gate:** price above SMA50 ∧ SMA20 above SMA50 → *Bullish*;
   both below → *Bearish*; otherwise *Sideways*.
3. **Volatility gate:** rolling vol > 1.5× its own 30-day rolling median ⇒
   *High Volatility* (extreme-variance days win the label).
4. Report % time, average return, and volatility per regime + a daily timeline.

The classifier is described as *pattern description*, not a predictive model.

### Strategies (`strategies.py`)
| ID | Rule | Logic |
|---|---|---|
| A | SMA crossover | long while SMA20 > SMA50 |
| B | RSI mean reversion | buy when RSI < 30, exit when RSI > 55 |
| C | Trend following | long only when `close > SMA50` ∧ `SMA20 > SMA50` |

All strategies are **long-only, educational simulations**.

### Backtesting (`backtest.py`)
* **No look-ahead:** a signal from the close of day *t* is applied to the return
  of day *t+1* only (`position.shift(1)`). A dedicated unit test asserts a
  strategy that "buys a spike day after seeing it" captures nothing.
* **Costs:** flat `cost_bps` per trade side (default 5 bps), charged when the
  position changes. No slippage/intraday fills — stated assumptions.
* **Outputs:** cumulative return, buy & hold baseline, trade count, win rate,
  max drawdown, volatility, Sharpe, equity curve, and a per-trade table.
* **Comparison table:** strategies A/B/C vs Buy & Hold, same costs & window.

### News sentiment (`sentiment.py`)
* Primary path: deterministic **lexicon classifier** (positive/negative word
  weights, basic negation handling). Fully reproducible, no API.
* Study: sentiment label vs the instrument's *next 5-day forward return*,
  reported as **observed association, never causation**.
* Optional AI (off by default): a small, clearly-labelled plain-English summary
  via any OpenAI-compatible endpoint (`OPENAI_API_KEY`). The core never depends
  on it.

## Running

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the printed URL (usually `http://localhost:8501`).

Sidebar controls:
* **Instrument** — SPY / QQQ / GLD / USO (ETF proxies).
* **Date range** — defaults to the last 3 years.
* **Compare** — select extra ETFs for the correlation heatmap.
* **Strategy** — A / B / C + the per-trade cost in basis points.
* **Technical parameters** — SMA windows, RSI period & thresholds.

### Tests

```bash
python -m pytest tests -q
```

59 tests covering return math, indicators, regime classification, strategy
signals, backtest correctness/costs, **look-ahead prevention**, sentiment, and
data cleaning. All tests run offline on synthetic data.

### CLI pipeline smoke test

```bash
python scripts/smoke_pipeline.py
```

## Limitations (be honest about these in an interview)

1. **Not real trading.** Backtests use ETF proxies, adjusted prices, and daily
   closes. Real futures trading involves contracts, margin, rollover and
   different execution — none of which is modelled here.
2. **Backtest assumptions simplified.** No slippage, no intraday fills, cash
   earns 0%, fixed flat cost, long-only. Results are upper-bound-ish estimates
   of rule behaviour, not expected live outcomes.
3. **Regime classifier and indicators are heuristics.** They organise history;
   they do not guarantee future regimes repeat.
4. **Small news sample** of illustrative headlines. Sentiment is lexicon-based
   and does not capture context, sarcasm, or market relevance.
5. **Correlation ≠ causation.** All reported relationships are in-sample
   observations over the selected window.
6. **Historical results never guarantee future performance.** Stated in the UI.

## Possible improvements

* Add more instruments / actual futures or index data (e.g. a free index API).
* Parameter-sweep backtests with walk-forward validation.
* Better execution model (bid/ask spread, slippage curves).
* Include more sophisticated regime features (trend strength, volume).
* Integrate a real news API while keeping the deterministic core unchanged.
* Add a scenario/optimization module: choose parameters by in-sample rules, then
  evaluate out-of-sample (still acknowledging overfitting risk).

## Project status

Educational portfolio project. Data downloads from a free public source; all
analysis, strategies, and results are reproducible. No live trading, no
profitability claims.