"""
fib_app.py — Tactical Charting & A-B-C Fibonacci Extension App
--------------------------------------------------------------
Program 3 in the workflow:
- ETFs (90% sleeve): pairs 1-year A-B-C Fibonacci pacing with trend_health.py
  diagnostics (does NOT override MP rotation weights).
- Stocks / QQQ (10% swing sleeve): tactical entry, invalidation, and trim zones.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import trend_health as th

PORTFOLIO_VALUE = 1_000_000.0
ETF_SLEEVE_PCT = 0.90
SWING_SLEEVE_PCT = 0.10

HEALTH_BADGE_COLOR = {
    "HEALTHY": "🟢 HEALTHY",
    "STRETCHED": "🟡 STRETCHED",
    "BROKEN": "🔴 BROKEN",
    "UNKNOWN": "⚪ UNKNOWN",
}

HEALTH_BADGE_MONO = {
    "HEALTHY": "[OK] HEALTHY",
    "STRETCHED": "[EXT] STRETCHED",
    "BROKEN": "[BRK] BROKEN",
    "UNKNOWN": "[N/A] UNKNOWN",
}


def _format_badge(state: str, mono: bool = False) -> str:
    key = str(state or "UNKNOWN").upper()
    palette = HEALTH_BADGE_MONO if mono else HEALTH_BADGE_COLOR
    return palette.get(key, f"[N/A] {key}" if mono else f"⚪ {key}")


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ohlc_1y(tickers: Tuple[str, ...]) -> Dict[str, pd.DataFrame]:
    """Fetches 1-year daily OHLCV DataFrames per ticker from Yahoo Finance."""
    out: Dict[str, pd.DataFrame] = {}
    if not tickers:
        return out

    raw = yf.download(
        tickers=list(tickers),
        period="1y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        return out

    if len(tickers) == 1:
        t = tickers[0]
        df = raw.dropna(how="all")
        if not df.empty:
            out[t] = df
        return out

    for t in tickers:
        if t in raw.columns.get_level_values(0):
            df = raw[t].dropna(how="all")
            if not df.empty:
                out[t] = df
    return out


def detect_abc_pivots(df: pd.DataFrame, lookback: int = 8) -> Tuple[int, int, int]:
    """
    Finds a recent swing Low (A) -> swing High (B) -> pullback Low (C)
    using simple fractal confirmation. Falls back to min/max/last-low windows.
    """
    close = df["Close"].dropna()
    low = df["Low"].dropna() if "Low" in df.columns else close
    high = df["High"].dropna() if "High" in df.columns else close
    n = len(close)
    if n < 20:
        return 0, max(0, n // 2), max(0, n - 1)

    highs: List[int] = []
    lows: List[int] = []
    for i in range(lookback, n - lookback):
        win_h = high.iloc[i - lookback : i + lookback + 1]
        win_l = low.iloc[i - lookback : i + lookback + 1]
        if float(high.iloc[i]) >= float(win_h.max()):
            highs.append(i)
        if float(low.iloc[i]) <= float(win_l.min()):
            lows.append(i)

    # Pick most recent A -> B -> C sequence where A < B < C
    for b_idx in reversed(highs):
        a_candidates = [i for i in lows if i < b_idx]
        c_candidates = [i for i in lows if i > b_idx]
        if a_candidates and c_candidates:
            a_idx = a_candidates[-1]
            c_idx = c_candidates[-1]
            if float(high.iloc[b_idx]) > float(low.iloc[a_idx]):
                return a_idx, b_idx, c_idx

    # Fallback: rolling 1Y anchors
    a_idx = int(np.argmin(low.values))
    b_slice = high.iloc[a_idx:]
    b_idx = a_idx + int(np.argmax(b_slice.values)) if len(b_slice) > 0 else a_idx
    c_slice = low.iloc[b_idx:]
    c_idx = b_idx + int(np.argmin(c_slice.values)) if len(c_slice) > 0 else n - 1
    if a_idx == b_idx:
        a_idx = 0
        b_idx = max(1, n // 2)
        c_idx = n - 1
    return a_idx, b_idx, c_idx


def compute_fib_levels(price_a: float, price_b: float, price_c: float) -> Dict[str, float]:
    """Computes A-B retracements (from B) and A-B-C extensions (from C)."""
    leg_ab = price_b - price_a
    return {
        "Retracement 0.382": price_b - 0.382 * leg_ab,
        "Retracement 0.500": price_b - 0.500 * leg_ab,
        "Retracement 0.618": price_b - 0.618 * leg_ab,
        "Extension 1.000": price_c + 1.000 * leg_ab,
        "Extension 1.272": price_c + 1.272 * leg_ab,
        "Extension 1.618": price_c + 1.618 * leg_ab,
        "Extension 2.000": price_c + 2.000 * leg_ab,
    }


def pacing_guidance(
    mode: str,
    last_price: float,
    levels: Dict[str, float],
    health_state: Optional[str] = None,
) -> Tuple[str, str]:
    """Translates Fib position + optional Trend Health state into a tactical note."""
    r_382 = levels["Retracement 0.382"]
    r_618 = levels["Retracement 0.618"]
    e_1272 = levels["Extension 1.272"]
    e_1618 = levels["Extension 1.618"]

    if last_price >= e_1618:
        base_action, base_note = "TRIM / HARVEST", "Price at or above 1.618 A-B-C extension; lock gains or trail stops."
    elif last_price >= e_1272:
        base_action, base_note = "SCALE TRIM", "Inside 1.272–1.618 expansion zone; avoid chasing fresh size."
    elif r_618 <= last_price <= r_382:
        base_action, base_note = "PULLBACK BUY ZONE", "Inside 0.382–0.618 retracement pocket; pace tranches."
    elif last_price < r_618:
        base_action, base_note = "CAUTION / RE-TEST", "Below 0.618 retracement; confirm structure reclaim before adding."
    else:
        base_action, base_note = "HOLD / TRAIL", "Between pullback zone and 1.272 extension; manage with stops."

    if mode == "ETF (90% Sleeve)" and health_state:
        hs = health_state.upper()
        if hs == "BROKEN":
            return "STAND ASIDE (HEALTH BROKEN)", "Trend Health is BROKEN; defer buys to MP cash-park rules."
        if hs == "STRETCHED" and "BUY" in base_action:
            return "PACE / HALF-TRANCHE", f"{base_note} (Trend Health is STRETCHED — split entry.)"

    return base_action, base_note


def build_fib_chart(
    ticker: str,
    df: pd.DataFrame,
    a_idx: int,
    b_idx: int,
    c_idx: int,
    levels: Dict[str, float],
) -> go.Figure:
    idx = df.index
    fig = go.Figure()

    if {"Open", "High", "Low", "Close"}.issubset(df.columns):
        fig.add_trace(
            go.Candlestick(
                x=idx,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=ticker,
            )
        )
    else:
        fig.add_trace(go.Scatter(x=idx, y=df["Close"], mode="lines", name=ticker))

    # A -> B -> C leg overlay
    pivot_x = [idx[a_idx], idx[b_idx], idx[c_idx]]
    pivot_y = [
        float(df["Low"].iloc[a_idx]) if "Low" in df.columns else float(df["Close"].iloc[a_idx]),
        float(df["High"].iloc[b_idx]) if "High" in df.columns else float(df["Close"].iloc[b_idx]),
        float(df["Low"].iloc[c_idx]) if "Low" in df.columns else float(df["Close"].iloc[c_idx]),
    ]
    fig.add_trace(
        go.Scatter(
            x=pivot_x,
            y=pivot_y,
            mode="lines+markers+text",
            text=["A", "B", "C"],
            textposition="top center",
            line=dict(color="#1f77b4", width=2, dash="dash"),
            name="A-B-C Pivots",
        )
    )

    palette = {
        "Retracement 0.382": "#888888",
        "Retracement 0.500": "#666666",
        "Retracement 0.618": "#444444",
        "Extension 1.000": "#2ca02c",
        "Extension 1.272": "#ff7f0e",
        "Extension 1.618": "#d62728",
        "Extension 2.000": "#9467bd",
    }
    for label, val in levels.items():
        fig.add_hline(
            y=val,
            line_dash="dot",
            line_color=palette.get(label, "#777777"),
            annotation_text=f"{label}: ${val:.2f}",
            annotation_position="right",
        )

    fig.update_layout(
        title=f"{ticker} — 1Y A-B-C Fibonacci Pacing",
        xaxis_rangeslider_visible=False,
        height=540,
        template="plotly_white",
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="Fibonacci Pacing (fib_app)", layout="wide")
    st.title("Tactical Charting — 1Y A–B–C Fibonacci Pacing")
    st.caption(
        f"Baseline ${PORTFOLIO_VALUE:,.0f} | "
        f"ETF Sleeve: {ETF_SLEEVE_PCT*100:.0f}% (${PORTFOLIO_VALUE*ETF_SLEEVE_PCT:,.0f}) | "
        f"Swing Sleeve: {SWING_SLEEVE_PCT*100:.0f}% (${PORTFOLIO_VALUE*SWING_SLEEVE_PCT:,.0f})"
    )

    cfg = th.load_config("config.json")
    universe = cfg.get("watchlist_universe", {})
    health_cfg = cfg.get("trend_health", {})
    etf_tickers = list(universe.keys()) if universe else ["VUG", "VTV", "SCHD", "IAU", "SGOV"]

    st.sidebar.header("Sleeve & Symbol")
    mode = st.sidebar.radio(
        "Workflow Path",
        ["ETF (90% Sleeve)", "Stock / Swing (10% Sleeve)"],
        index=0,
    )
    mono_badges = st.sidebar.checkbox("High-Contrast / Print Badges", value=False)
    fractal_lb = st.sidebar.slider("Pivot Lookback (Bars)", 4, 20, 8, 1)

    if mode == "ETF (90% Sleeve)":
        symbol = st.sidebar.selectbox("Config ETF", etf_tickers, index=etf_tickers.index("VUG") if "VUG" in etf_tickers else 0)
    else:
        custom_sym = st.sidebar.text_input("Stock or Swing Ticker", value="QQQ").strip().upper()
        symbol = custom_sym or "QQQ"

    fetch_set = tuple(dict.fromkeys([symbol, "SPY", "RSP", "HYG", "TLT", "LQD", "IEF", *etf_tickers[:0]]))
    data_map = fetch_ohlc_1y(fetch_set)
    df = data_map.get(symbol)

    if df is None or df.empty or "Close" not in df.columns:
        st.warning(f"No 1-year OHLC data returned for {symbol}.")
        return

    auto_a, auto_b, auto_c = detect_abc_pivots(df, lookback=fractal_lb)
    n_bars = len(df)

    st.sidebar.subheader("A–B–C Pivot Override")
    manual_override = st.sidebar.checkbox("Manual A / B / C Bar Indices", value=False)
    if manual_override:
        a_idx = st.sidebar.slider("A (Swing Low)", 0, n_bars - 3, auto_a)
        b_idx = st.sidebar.slider("B (Swing High)", a_idx + 1, n_bars - 2, max(a_idx + 1, auto_b))
        c_idx = st.sidebar.slider("C (Pullback Low)", b_idx + 1, n_bars - 1, max(b_idx + 1, auto_c))
    else:
        a_idx, b_idx, c_idx = auto_a, auto_b, auto_c

    price_a = float(df["Low"].iloc[a_idx]) if "Low" in df.columns else float(df["Close"].iloc[a_idx])
    price_b = float(df["High"].iloc[b_idx]) if "High" in df.columns else float(df["Close"].iloc[b_idx])
    price_c = float(df["Low"].iloc[c_idx]) if "Low" in df.columns else float(df["Close"].iloc[c_idx])
    last_price = float(df["Close"].iloc[-1])

    levels = compute_fib_levels(price_a, price_b, price_c)

    health_state: Optional[str] = None
    health_score: Optional[float] = None
    if mode == "ETF (90% Sleeve)" and symbol in universe:
        close_df = pd.DataFrame({k: v["Close"] for k, v in data_map.items() if "Close" in v.columns})
        high_df = pd.DataFrame({k: v["High"] for k, v in data_map.items() if "High" in v.columns})
        low_df = pd.DataFrame({k: v["Low"] for k, v in data_map.items() if "Low" in v.columns})
        weekly_df = close_df.resample("W-FRI").last().dropna(how="all")
        report = th.evaluate_trend_health(
            ticker=symbol,
            daily_close=close_df,
            weekly_close=weekly_df,
            meta=universe.get(symbol, {}),
            health_cfg=health_cfg,
            daily_high=high_df,
            daily_low=low_df,
        )
        health_state = report.state
        health_score = report.score

    action, guidance = pacing_guidance(mode, last_price, levels, health_state=health_state)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Last Close", f"${last_price:.2f}")
    m2.metric("A -> B -> C", f"${price_a:.2f} -> ${price_b:.2f} -> ${price_c:.2f}")
    m3.metric("Pacing Call", action)
    if health_state is not None:
        m4.metric("Trend Health", _format_badge(health_state, mono=mono_badges), f"Score: {health_score:.1f}")
    else:
        m4.metric("Sleeve Context", "10% Swing ($100k)", "Use scanner + stops")

    st.info(guidance)

    fig = build_fib_chart(symbol, df, a_idx, b_idx, c_idx, levels)
    st.plotly_chart(fig, use_container_width=True)

    level_rows = [
        {
            "Level": k,
            "Price": f"${v:.2f}",
            "Dist vs Last (%)": f"{((v - last_price) / last_price) * 100:+.2f}%",
        }
        for k, v in levels.items()
    ]
    st.dataframe(pd.DataFrame(level_rows), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
