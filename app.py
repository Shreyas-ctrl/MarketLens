"""MarketLens — Financial Market Analytics & Strategy Simulator.

Streamlit dashboard entry point. Renders the single-instrument analysis
workflows (overview, price/volume, technicals, regimes, statistics, backtest,
sentiment, insights) plus an optional multi-instrument correlation study.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from marketlens.analysis.backtest import compare_strategies, run_backtest
from marketlens.analysis.indicators import compute_indicators, descriptions
from marketlens.analysis.regimes import classify_regime, regime_summary
from marketlens.analysis.statistics import correlation_matrix, instrument_statistics
from marketlens.analysis.strategies import STRATEGY_FUNCS, strategy_description
from marketlens.config import (
    BACKTEST_DEFAULTS,
    INDICATOR_DEFAULTS,
    INSTRUMENTS,
    REGIME_DEFAULTS,
    STRATEGY_DEFAULTS,
    SENTIMENT_DEFAULTS,
)
from marketlens.data import DataUnavailableError, load_instrument
from marketlens.insights import (
    correlation_insights,
    market_insights,
    regime_insights,
    sentiment_insights,
    strategy_insights,
)
from marketlens.news.sample_news import sample_news_for
from marketlens.sentiment.sentiment import (
    label_dataset,
    sentiment_correlation,
    sentiment_distribution,
    sentiment_vs_forward_return,
)

# ---------------------------------------------------------------------------
# Page config & visual constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MarketLens - Financial Market Analytics & Strategy Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#1f77b4"
POSITIVE_COLOR = "#2e8b57"
NEGATIVE_COLOR = "#c0392b"
NEUTRAL_COLOR = "#7f8c8d"

TRADING_DAYS = 252
BACKTEST = BACKTEST_DEFAULTS
SENTIMENT = SENTIMENT_DEFAULTS


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def pct(x: float, signed: bool = False) -> str:
    sign = "+" if signed and x > 0 else ""
    return f"{sign}{x * 100:.2f}%"


def num(x: float, digits: int = 2) -> str:
    return f"{x:,.{digits}f}"


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=3600)
def load_data(symbol: str, start: str, end: str | None) -> tuple[pd.DataFrame, str]:
    """Load + cache an instrument frame for the selected (start, end) range."""
    result = load_instrument(symbol, start, end)
    return result.frame, result.source


def current_range_default() -> tuple[date, date]:
    today = date.today()
    return date(today.year - 3, today.month, today.day), today


def sidebar_config() -> dict:
    """Collect all user controls into a plain dict for the page functions."""
    st.sidebar.header("MarketLens")
    st.sidebar.caption("Financial Market Analytics & Strategy Simulator")

    with st.sidebar.expander("Instrument & Date Range", expanded=True):
        symbol = st.selectbox(
            "Instrument (ETF proxy)",
            list(INSTRUMENTS.keys()),
            format_func=lambda s: f"{s} - {INSTRUMENTS[s]}",
        )
        default_start, default_end = current_range_default()
        start_date = st.date_input("Start date", default_start)
        end_date = st.date_input(
            "End date", default_end, max_value=date.today(), min_value=date(2000, 1, 1)
        )
        if start_date > end_date:
            st.sidebar.error("Start date must be before end date.")
            st.stop()
        compare_symbols = st.multiselect(
            "Compare (for correlations)",
            [s for s in INSTRUMENTS if s != symbol],
            default=["QQQ"] if symbol == "SPY" else [],
            help="Select one or more extra ETFs to build the correlation study.",
        )

    with st.sidebar.expander("Strategy Backtest", expanded=True):
        strategy_key = st.selectbox(
            "Strategy",
            list(STRATEGY_FUNCS.keys()),
            format_func=lambda k: f"{STRATEGY_NAMES_SHORT[k]}",
        )
        cost_bps = st.slider(
            "Cost per trade side (bps)",
            min_value=0,
            max_value=50,
            value=int(BACKTEST.cost_bps),
            step=5,
            help="Charged every time the simulated position changes.",
        )

    with st.sidebar.expander("Technical Parameters", expanded=False):
        sma_fast = st.number_input("Fast SMA window", 5, 60, STRATEGY_DEFAULTS.sma_fast)
        sma_slow = st.number_input("Slow SMA window", 20, 200, STRATEGY_DEFAULTS.sma_slow)
        rsi_period = st.number_input("RSI period", 2, 50, STRATEGY_DEFAULTS.rsi_period)
        rsi_buy = st.number_input("RSI buy threshold", 1.0, 50.0, STRATEGY_DEFAULTS.rsi_buy_threshold, 1.0)
        rsi_exit = st.number_input("RSI exit threshold", 50.0, 99.0, STRATEGY_DEFAULTS.rsi_exit_threshold, 1.0)

    st.sidebar.divider()
    st.sidebar.caption(
        "**Educational use only.** Historical results do not predict future "
        "performance. ETF data is a proxy, not actual futures data."
    )
    return {
        "symbol": symbol,
        "start": str(start_date),
        "end": str(end_date),
        "compare_symbols": compare_symbols,
        "strategy_key": strategy_key,
        "cost_bps": float(cost_bps),
        "sma_fast": int(sma_fast),
        "sma_slow": int(sma_slow),
        "rsi_period": int(rsi_period),
        "rsi_buy": float(rsi_buy),
        "rsi_exit": float(rsi_exit),
    }


STRATEGY_NAMES_SHORT = {
    "sma_crossover": "A - SMA Crossover",
    "rsi_mean_reversion": "B - RSI Mean Reversion",
    "trend_following": "C - Trend Following",
}


def load_main_frame(cfg: dict) -> pd.DataFrame:
    """Load and slice the main instrument frame."""
    frame, source = load_data(cfg["symbol"], cfg["start"], cfg["end"])
    if source == "cache":
        st.sidebar.warning(
            f"Live data unavailable for {cfg['symbol']} - using a cached copy. "
            "Values may not reflect the latest market data."
        )
    return frame


# ---------------------------------------------------------------------------
# Section 1 - Market Overview
# ---------------------------------------------------------------------------
def market_overview(frame: pd.DataFrame, cfg: dict) -> None:
    st.subheader("1. Market Overview")
    stats = instrument_statistics(frame)
    cols = st.columns(5)
    cards = [
        ("Latest price", num(stats["latest_price"], 2), "last close"),
        ("Daily return (latest)", pct(stats["latest_daily_return"], signed=True), "vs prior close"),
        ("Cumulative return", pct(stats["cumulative_return"], signed=True), f"over {len(frame)} trading days"),
        ("Ann. volatility", pct(stats["annualised_volatility"]), "std of daily returns"),
        ("Max drawdown", pct(stats["max_drawdown"]), "worst peak-to-trough"),
    ]
    for col, (label, value, hint) in zip(cols, cards):
        col.metric(label, value, hint)
    cols = st.columns(5)
    cards2 = [
        ("Mean daily return", pct(stats["mean_daily_return"], signed=True), ""),
        ("Median daily return", pct(stats["median_daily_return"], signed=True), ""),
        ("Avg. volume", num(stats["avg_volume"], 0), "shares/day"),
        ("Win rate (up days)", pct(stats["win_rate"]), "fraction of positive days"),
        ("Date range", f"{frame.index[0].date()} → {frame.index[-1].date()}", cfg["symbol"]),
    ]
    for col, (label, value, hint) in zip(cols, cards2):
        col.metric(label, value, hint)
    st.caption(
        f"Source:  yfinance ({cfg['symbol']}). Risk-free rate assumed 0.0 for the "
        "Sharpe ratio. ETF prices are proxies - not identical to futures contracts."
    )


# ---------------------------------------------------------------------------
# Section 2 - Price & Volume
# ---------------------------------------------------------------------------
def price_volume(frame: pd.DataFrame) -> None:
    st.subheader("2. Price & Volume")
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.03,
    )
    fig.add_trace(
        go.Candlestick(
            x=frame.index,
            open=frame["open"],
            high=frame["high"],
            low=frame["low"],
            close=frame["close"],
            name="Price",
            increasing_line_color=POSITIVE_COLOR,
            decreasing_line_color=NEGATIVE_COLOR,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=frame.index, y=frame["volume"], name="Volume", marker_color=ACCENT, opacity=0.6),
        row=2,
        col=1,
    )
    fig.update_layout(
        height=520,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_xaxes(title_text="")
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Section 3 - Technical Analysis
# ---------------------------------------------------------------------------
def technical_analysis(frame: pd.DataFrame, cfg: dict) -> None:
    st.subheader("3. Technical Analysis")
    ind = compute_indicators(
        frame,
        sma_fast=cfg["sma_fast"],
        sma_slow=cfg["sma_slow"],
        ema_fast=INDICATOR_DEFAULTS.ema_fast,
        rsi_period=cfg["rsi_period"],
    )
    window = st.radio(
        "Display window",
        ["30d", "90d", "180d", "1y", "All"],
        index=3,
        horizontal=True,
    )
    window_map = {"30d": 30, "90d": 90, "180d": 180, "1y": 365}
    n = window_map.get(window)
    view = ind.tail(n) if n else ind

    with st.expander("What do these indicators actually measure?"):
        for name, text in descriptions().items():
            st.markdown(f"**{name}** — {text}")

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.5, 0.25, 0.25],
        vertical_spacing=0.04,
        subplot_titles=("Price with moving averages & support/resistance", "RSI", "MACD"),
    )
    fig.add_trace(go.Scatter(x=view.index, y=view["close"], name="Close", line=dict(width=1, color="#111111")), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=view.index, y=view["sma_fast"], name=f"SMA {cfg['sma_fast']}", line=dict(width=1.2, color="#1f77b4")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["sma_slow"], name=f"SMA {cfg['sma_slow']}", line=dict(width=1.2, color="#ff7f0e")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["ema_fast"], name=f"EMA {INDICATOR_DEFAULTS.ema_fast}", line=dict(width=1, dash="dot", color="#2ca02c")),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=view.index, y=view["support"], name="Support (20d)", line=dict(width=1, dash="dash", color="#9467bd")), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["resistance"], name="Resistance (20d)", line=dict(width=1, dash="dash", color="#d62728")), row=1, col=1)

    fig.add_trace(go.Scatter(x=view.index, y=view["rsi"], name="RSI", line=dict(color="#17becf")), row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color=NEGATIVE_COLOR, row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color=POSITIVE_COLOR, row=2, col=1)

    fig.add_trace(go.Scatter(x=view.index, y=view["macd"], name="MACD", line=dict(color="#1f77b4")), row=3, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["macd_signal"], name="Signal", line=dict(color="#ff7f0e")), row=3, col=1)
    fig.add_trace(go.Bar(x=view.index, y=view["macd_hist"], name="Histogram", marker_color="#b0b8c0", opacity=0.5), row=3, col=1)

    fig.update_layout(height=780, margin=dict(l=20, r=20, t=40, b=20), legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, width="stretch")

    vol = view[["close", "rolling_vol"]].dropna()
    if not vol.empty:
        st.markdown("**Rolling volatility (annualised)**")
        fig2 = px.line(vol, x=vol.index, y="rolling_vol", labels={"rolling_vol": "Ann. volatility", "index": ""})
        fig2.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig2, width="stretch")


# ---------------------------------------------------------------------------
# Section 4 - Market Regimes
# ---------------------------------------------------------------------------
def market_regimes(frame: pd.DataFrame, cfg: dict) -> None:
    st.subheader("4. Market Regimes")
    labels = classify_regime(
        frame,
        sma_fast_window=cfg["sma_fast"],
        sma_slow_window=cfg["sma_slow"],
        vol_multiplier=REGIME_DEFAULTS.vol_multiplier,
    )
    rets = frame["close"].pct_change().dropna()
    summary = regime_summary(labels, rets)
    if summary.empty:
        st.warning("Not enough history to classify regimes (need more than the slow SMA window).")
        return

    st.markdown(
        "Deterministic rules: price & fast-SMA position relative to the slow SMA, "
        "with a volatility gate (trailing vol > 1.5× its own 30-day median marks "
        "**High Volatility**). Pattern description, not a predictive model."
    )
    c1, c2 = st.columns([0.4, 0.6])
    with c1:
        pie = px.pie(summary, names="regime", values="pct_time", hole=0.45)
        pie.update_traces(textinfo="percent+label")
        pie.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(pie, width="stretch")
    with c2:
        st.dataframe(
            summary.assign(
                pct_time=summary["pct_time"].map(lambda v: pct(v)),
                avg_daily_return=summary["avg_daily_return"].map(lambda v: pct(v, signed=True)),
                ann_vol=summary["ann_vol"].map(pct),
                cumulative_return=summary["cumulative_return"].map(lambda v: pct(v, signed=True)),
            ),
            width="stretch",
            hide_index=True,
        )
    st.markdown("**Regime timeline** (each day coloured by its label)")
    timeline = labels.rename("regime").reset_index()
    xcol = timeline.columns[0]  # the date column, whatever it is called
    timeline["_y"] = 1
    fig = px.scatter(
        timeline,
        x=xcol,
        y="_y",
        color="regime",
        hover_data={"regime": True},
    )
    fig.update_yaxes(visible=False, showticklabels=False)
    fig.update_layout(height=120, margin=dict(l=10, r=10, t=20, b=10), showlegend=True)
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Section 5 - Statistical Analysis
# ---------------------------------------------------------------------------
def statistical_analysis(frame: pd.DataFrame, cfg: dict) -> None:
    st.subheader("5. Statistical Analysis")
    stats = instrument_statistics(frame)

    def fmt(metric: str, v: float) -> str:
        if metric in {"Mean daily return", "Median daily return", "Cumulative return"}:
            return pct(v, signed=True)
        if metric in {"Annualised volatility", "Win rate (up days)"}:
            return pct(v)
        if metric == "Maximum drawdown":
            return pct(v)  # v is already negative; pct() keeps the minus sign
        if metric == "Sharpe ratio (rf = 0)":
            return f"{v:.2f}"
        return f"{v * 100:.3f}%"  # std deviation (daily) in percent

    rows = pd.DataFrame(
        [
            ("Mean daily return", stats["mean_daily_return"]),
            ("Median daily return", stats["median_daily_return"]),
            ("Std. deviation (daily)", stats["std_daily_return"]),
            ("Annualised volatility", stats["annualised_volatility"]),
            ("Maximum drawdown", stats["max_drawdown"]),
            ("Sharpe ratio (rf = 0)", stats["sharpe_ratio"]),
            ("Win rate (up days)", stats["win_rate"]),
            ("Cumulative return", stats["cumulative_return"]),
        ],
        columns=["Metric", "Value"],
    )
    rows["Value"] = [fmt(m, v) for m, v in rows.itertuples(index=False)]
    c1, c2 = st.columns([0.3, 0.7])
    with c1:
        st.dataframe(rows, width="stretch", hide_index=True)
    with c2:
        rets = frame["close"].pct_change().dropna()
        fig = px.histogram(
            rets * 100,
            nbins=80,
            labels={"value": "Daily return (%)", "count": "Days"},
            color_discrete_sequence=[ACCENT],
        )
        fig.update_layout(height=340, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Assumptions** — Sharpe uses a 0.0% risk-free rate: "
                "Sharpe = mean(daily excess return)/std(daily) × √252.")

    frames = {cfg["symbol"]: frame}
    for extra in cfg["compare_symbols"]:
        try:
            ef, _src = load_data(extra, cfg["start"], cfg["end"])
            frames[extra] = ef
        except DataUnavailableError:
            st.warning(f"Could not load comparison instrument {extra}.")
    if len(frames) >= 2:
        corr = correlation_matrix(frames)
        if not corr.empty:
            st.markdown("**Cross-instrument correlation (daily returns, common dates)**")
            fig = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
            )
            fig.update_layout(height=420, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Section 6 - Strategy Backtest
# ---------------------------------------------------------------------------
def run_chosen_strategy(frame: pd.DataFrame, cfg: dict, key: str):
    """Run a single strategy through the backtester."""
    func = STRATEGY_FUNCS[key]
    params = {
        "sma_fast": cfg["sma_fast"],
        "sma_slow": cfg["sma_slow"],
        "rsi_period": cfg["rsi_period"],
        "rsi_buy_threshold": cfg["rsi_buy"],
        "rsi_exit_threshold": cfg["rsi_exit"],
    }
    import inspect

    sig = inspect.signature(func).parameters
    kwargs = {k: v for k, v in params.items() if k in sig}
    position = func(frame, **kwargs)
    return run_backtest(frame, position, cost_bps=cfg["cost_bps"])


def strategy_backtest(frame: pd.DataFrame, cfg: dict) -> None:
    st.subheader("6. Strategy Backtest")
    st.markdown(
        f"Running **{STRATEGY_NAMES_SHORT[cfg['strategy_key']]}**: "
        f"{strategy_description(cfg['strategy_key'])}"
    )
    selected = run_chosen_strategy(frame, cfg, cfg["strategy_key"])
    m = selected.metrics

    st.markdown("**Assumptions backing this simulation**")
    st.caption(
        "1) A signal from the close of day *t* is applied from the close of day *t+1* "
        "(no look-ahead).  "
        "2) Flat cost per trade side: "
        f"{cfg['cost_bps']:.0f} bps(s), charged when the position changes.  "
        "3) Long-only, cash earns 0. 4) No slippage, no intraday fills. 5) Risk-free = 0."
    )

    cols = st.columns(6)
    kpis = [
        ("Cumulative return", pct(m["cumulative_return"], signed=True)),
        ("Buy & hold", pct(m["buy_hold_return"], signed=True)),
        ("Trades", str(m["n_trades"])),
        ("Win rate", pct(m["win_rate"])),
        ("Max drawdown", pct(m["max_drawdown"])),
        ("Sharpe ratio", f"{m['sharpe_ratio']:.2f}"),
    ]
    for col, (label, value) in zip(cols, kpis):
        col.metric(label, value)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=selected.equity.index, y=selected.equity, name="Strategy equity", line=dict(color=ACCENT, width=2)))
    fig.add_trace(go.Scatter(x=selected.buy_hold_equity.index, y=selected.buy_hold_equity, name="Buy & Hold", line=dict(color="#999999", width=1.5, dash="dash")))
    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
        yaxis_title="Growth of 1.0",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, width="stretch")

    if selected.trades:
        trades_df = pd.DataFrame(
            [
                {
                    "Enter": t["enter_date"].date(),
                    "Exit": t["exit_date"].date(),
                    "Days": int(t["holding_period_days"]),
                    "Trade return": pct(t["return"], signed=True),
                }
                for t in selected.trades
            ]
        )
        st.markdown(f"**Round trips ({len(selected.trades)} total)**")
        st.dataframe(trades_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Section 7 - News sentiment
# ---------------------------------------------------------------------------
def news_sentiment(frame: pd.DataFrame, cfg: dict) -> None:
    st.subheader("7. News Sentiment")
    st.markdown(
        "Headlines come from a **local sample dataset** (clearly illustrative, "
        "not real news) so the analysis runs offline. Sentiment is scored with a "
        "deterministic financial lexicon - no LLM required."
    )
    news = sample_news_for(instrument=cfg["symbol"], start=cfg["start"], end=cfg["end"])
    if news.empty:
        st.info(f"No sample headlines for {cfg['symbol']} in this window.")
        return

    labeled = label_dataset(news)
    dist = sentiment_distribution(news)

    c1, c2 = st.columns([0.35, 0.65])
    with c1:
        fig = px.bar(
            dist,
            x="label",
            y="count",
            color="label",
            color_discrete_map={
                "positive": POSITIVE_COLOR,
                "neutral": NEUTRAL_COLOR,
                "negative": NEGATIVE_COLOR,
            },
            text="count",
        )
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.scatter(
            labeled,
            x="date",
            y="sentiment_score",
            color="sentiment_label",
            color_discrete_map={
                "positive": POSITIVE_COLOR,
                "neutral": NEUTRAL_COLOR,
                "negative": NEGATIVE_COLOR,
            },
            hover_data=["title"],
        )
        fig.add_hline(y=0, line_dash="dot", line_color="#666")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Sentiment score")
        st.plotly_chart(fig, width="stretch")

    rel = sentiment_vs_forward_return(news, frame, SENTIMENT.forward_return_days)
    corr = sentiment_correlation(news, frame)
    if not rel.empty and rel["count"].sum() > 0:
        st.markdown(
            f"**Observed relationship with the next {SENTIMENT.forward_return_days}-day return** "
            f"(association only, never causation). Pearson correlation: {corr:.2f}"
        )
        st.dataframe(
            rel.assign(
                mean=rel["mean"].map(lambda v: pct(v, signed=True)),
                median=rel["median"].map(lambda v: pct(v, signed=True)),
            ).rename(columns={"mean": "Avg forward return", "median": "Median", "count": "Headlines"}),
            width="stretch",
            hide_index=True,
        )

    st.markdown("**Example headlines**")
    st.dataframe(
        labeled[["date", "sentiment_label", "sentiment_score", "title"]].rename(
            columns={
                "date": "Date",
                "sentiment_label": "Label",
                "sentiment_score": "Score",
                "title": "Headline",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    optional_ai_explainer(labeled)


def optional_ai_explainer(labeled: pd.DataFrame) -> None:
    """Small, strictly optional AI feature: a plain-language summary of the
    sentiment data via any OpenAI-compatible endpoint. Off by default; the app
    never depends on it."""
    import os

    import requests

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
    endpoint = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions").strip()

    with st.expander("Optional AI summary (labelled, not fact)"):
        if not api_key:
            st.caption(
                "Disabled: set the OPENAI_API_KEY environment variable to enable a "
                "small AI helper that rewrites these observations in plain English. "
                "It is optional and never used by the core analysis."
            )
            return
        prompt = (
            "Act as a junior market analyst. Summarise the headline sentiment data "
            "below in 3-4 plain-English sentences. Be measured, do not claim "
            "causation, and note this is illustrative sample data.\n\n"
            + labeled[["date", "sentiment_label", "title"]].to_string(index=False)
        )
        if st.button("Generate AI summary"):
            try:
                resp = requests.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2,
                    },
                    timeout=60,
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
                st.info("AI-generated summary (for illustration only, not market truth).")
                st.write(text)
            except Exception as exc:
                st.error(f"AI call failed ({exc}). The rest of the app is unaffected.")


# ---------------------------------------------------------------------------
# Section 8 - Insights + comparison + disclaimer
# ---------------------------------------------------------------------------
def research_insights(frame: pd.DataFrame, cfg: dict) -> None:
    st.subheader("8. Research Insights")
    ind = compute_indicators(
        frame,
        sma_fast=cfg["sma_fast"],
        sma_slow=cfg["sma_slow"],
        ema_fast=INDICATOR_DEFAULTS.ema_fast,
        rsi_period=cfg["rsi_period"],
    )
    stats = instrument_statistics(frame)
    labels = classify_regime(frame, sma_fast_window=cfg["sma_fast"], sma_slow_window=cfg["sma_slow"])
    summary = regime_summary(labels, frame["close"].pct_change().dropna())
    selected = run_chosen_strategy(frame, cfg, cfg["strategy_key"])
    results = {STRATEGY_NAMES_SHORT[k]: run_chosen_strategy(frame, cfg, k) for k in STRATEGY_FUNCS}
    comparison = compare_strategies(results, frame)

    blocks: list[tuple[str, str]] = list(market_insights(stats, ind))
    blocks += regime_insights(summary)
    blocks += strategy_insights(comparison, STRATEGY_NAMES_SHORT[cfg["strategy_key"]], cfg["cost_bps"])

    frames = {cfg["symbol"]: frame}
    for extra in cfg["compare_symbols"]:
        try:
            ef, _ = load_data(extra, cfg["start"], cfg["end"])
            frames[extra] = ef
        except DataUnavailableError:
            pass
    if len(frames) >= 2:
        corr = correlation_matrix(frames)
        if not corr.empty:
            blocks += correlation_insights(corr)

    news = sample_news_for(instrument=cfg["symbol"], start=cfg["start"], end=cfg["end"])
    if not news.empty:
        rel = sentiment_vs_forward_return(news, frame, SENTIMENT.forward_return_days)
        corr_s = sentiment_correlation(news, frame)
        blocks += sentiment_insights(rel, corr_s, len(news))

    for heading, body in blocks:
        st.markdown(f"- **{heading}:** {body}")

    st.divider()
    st.subheader("Strategy Comparison")
    table = comparison.copy()
    for col in ["Cumulative Return", "Max Drawdown", "Sharpe Ratio", "Ann. Volatility"]:
        table[col] = (
            table[col]
            .map(pct)
            if col != "Sharpe Ratio"
            else table[col].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
        )
    table["Win Rate"] = table["Win Rate"].map(lambda v: pct(v) if pd.notna(v) else "-")
    table["Trades"] = table["Trades"].astype(str)
    table["Avg Holding (days)"] = table["Avg Holding (days)"].map(
        lambda v: f"{v:.0f}" if pd.notna(v) else "-"
    )
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption(
        "All three strategies + buy & hold share the same cost assumptions "
        f"({cfg['cost_bps']:.0f} bps per side) and the same window. Historical "
        "backtest results do **not** guarantee future performance."
    )


# ---------------------------------------------------------------------------
# Header + main flow
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("📈 MarketLens")
    st.subheader("Financial Market Analytics & Strategy Simulator")
    st.caption(
        "An educational research tool: statistics, pattern identification, "
        "technical indicators, rule-based strategies and honest backtesting - "
        "built for reproducible analysis, not for profit claims."
    )
    st.divider()

    cfg = sidebar_config()
    try:
        frame = load_main_frame(cfg)
    except DataUnavailableError as exc:
        st.error(str(exc))
        st.stop()

    if len(frame) < 60:
        st.warning("Not enough data in the selected range (need ~60 trading days).")

    market_overview(frame, cfg)
    st.divider()
    price_volume(frame)
    st.divider()
    technical_analysis(frame, cfg)
    st.divider()
    market_regimes(frame, cfg)
    st.divider()
    statistical_analysis(frame, cfg)
    st.divider()
    strategy_backtest(frame, cfg)
    st.divider()
    news_sentiment(frame, cfg)
    st.divider()
    research_insights(frame, cfg)

    st.divider()
    st.caption(
        "MarketLens · data: yfinance (ETF proxies) · sentiment: local sample "
        "dataset · methodology: deterministic and reproducible. Educational "
        "project; nothing here is investment advice."
    )


if __name__ == "__main__":
    # Streamlit runs the script as __main__, preserving this entry point, while
    # still allowing `python -m py_compile app.py` style checks without a runtime.
    main()