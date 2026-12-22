"""
fib.py — Standalone Tactical Fibonacci Pacing & Exit App
----------------------------------------------------------
Supports:
- Bullish A-B-C (Low -> High -> Pullback Low): 0.618 retrace buy zone,
  0.786 invalidation, and 3-tier profit-taking extensions (0.618 / 1.000 / 1.618).
- Bearish A-B-C (High -> Low -> Bounce High): sell-the-bounce / exit-rally
  levels, 0.786 reclaim invalidation, and downside targets.
- Optional trend_health.py overlay for ETFs (90% sleeve) without overriding MP weights.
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


def detect_abc_pivots(
    df: pd.DataFrame,
    direction: str = "Bullish (Buy / Trim)",
    lookback: int = 8,
) -> Tuple[int, int, int]:
    """
    Detects recent A -> B -> C pivot indices.
    - Bullish: Low (A) -> High (B) -> Pullback Low (C)
    - Bearish: High (A) -> Low (B) -> Bounce High (C)
    """
    close = df["Close"].dropna()
    high = df["High"].dropna() if "High" in df.columns else close
    low = df["Low"].dropna() if "Low" in df.columns else close
    n = len(close)
    if n < 20:
        return 0, max(0, n // 2), max(0, n - 1)

    is_bearish = direction.lower().startswith("bear")
    piv_1: List[int] = []
    piv_2: List[int] = []

    for i in range(lookback, n - lookback):
        win_h = high.iloc[i - lookback : i + lookback + 1]
        win_l = low.iloc[i - lookback : i + lookback + 1]
        if not is_bearish:
            if float(low.iloc[i]) <= float(win_l.min()):
                piv_1.append(i)
            if float(high.iloc[i]) >= float(win_h.max()):
                piv_2.append(i)
        else:
            if float(high.iloc[i]) >= float(win_h.max()):
                piv_1.append(i)
            if float(low.iloc[i]) <= float(win_l.min()):
                piv_2.append(i)

    # Most recent A -> B -> C where A < B < C
    for b_idx in reversed(piv_2):
        a_cands = [i for i in piv_1 if i < b_idx]
        c_cands = [i for i in piv_1 if i > b_idx]
        if a_cands and c_cands:
            a_idx, c_idx = a_cands[-1], c_cands[-1]
            if not is_bearish and float(high.iloc[b_idx]) > float(low.iloc[a_idx]):
                return a_idx, b_idx, c_idx
            if is_bearish and float(low.iloc[b_idx]) < float(high.iloc[a_idx]):
                return a_idx, b_idx, c_idx

    # Fallback anchors
    if not is_bearish:
        a_idx = int(np.argmin(low.values))
        b_slice = high.iloc[a_idx:]
        b_idx = a_idx + int(np.argmax(b_slice.values)) if len(b_slice) > 0 else a_idx
        c_slice = low.iloc[b_idx:]
        c_idx = b_idx + int(np.argmin(c_slice.values)) if len(c_slice) > 0 else n - 1
    else:
        a_idx = int(np.argmax(high.values))
        b_slice = low.iloc[a_idx:]
        b_idx = a_idx + int(np.argmin(b_slice.values)) if len(b_slice) > 0 else a_idx
        c_slice = high.iloc[b_idx:]
        c_idx = b_idx + int(np.argmax(c_slice.values)) if len(c_slice) > 0 else n - 1

    if a_idx == b_idx:
        a_idx, b_idx, c_idx = 0, max(1, n // 2), n - 1
    return a_idx, b_idx, c_idx


def compute_fib_levels(
    price_a: float,
    price_b: float,
    price_c: float,
    direction: str = "Bullish (Buy / Trim)",
    closeout_ext: float = 1.618,
) -> Dict[str, float]:
    """
    Computes A-B-C levels for either side:
    - Bullish: 0.618 pullback buy, 0.786 invalidation, 3-tier extensions (0.618, 1.000, closeout_ext).
    - Bearish: 0.618 bounce sell/exit, 0.786 reclaim invalidation, downside extensions.
    """
    if not direction.lower().startswith("bear"):
        leg_ab = price_b - price_a
        return {
            "Buy Zone (0.618 Retrace)": price_b - 0.618 * leg_ab,
            "Stop / Invalidation (0.786 Retrace)": price_b - 0.786 * leg_ab,
            "Target 1 (0.618 Ext)": price_c + 0.618 * leg_ab,
            "Target 2 (1.000 Ext)": price_c + 1.000 * leg_ab,
            f"Target 3 Closeout ({closeout_ext:.3f} Ext)": price_c + closeout_ext * leg_ab,
        }

    leg_ab = price_a - price_b
    return {
        "Sell / Exit Bounce (0.618 Retrace)": price_b + 0.618 * leg_ab,
        "Reclaim / Cancel Sell (0.786 Retrace)": price_b + 0.786 * leg_ab,
        "Downside T1 (0.618 Ext)": price_c - 0.618 * leg_ab,
        "Downside T2 (1.000 Ext)": price_c - 1.000 * leg_ab,
        f"Downside T3 ({closeout_ext:.3f} Ext)": price_c - closeout_ext * leg_ab,
    }


def pacing_guidance(
    mode: str,
    direction: str,
    last_price: float,
    price_c: float,
    levels: Dict[str, float],
    closeout_ext: float = 1.618,
    health_state: Optional[str] = None,
) -> Tuple[str, str]:
    """Combines A-B-C levels, structural invalidation, and Trend Health into one call."""
    is_bearish = direction.lower().startswith("bear")
    hs = str(health_state or "").upper()

    if not is_bearish:
        buy_618 = levels["Buy Zone (0.618 Retrace)"]
        inv_786 = levels["Stop / Invalidation (0.786 Retrace)"]
        t1 = levels["Target 1 (0.618 Ext)"]
        t2 = levels["Target 2 (1.000 Ext)"]
        t3 = levels[f"Target 3 Closeout ({closeout_ext:.3f} Ext)"]

        if last_price < inv_786 or last_price < price_c:
            return "SELL / EXIT", "Broke 0.786 invalidation or C-pivot structure; cut/exit rather than averaging down."
        if last_price >= t3:
            return "CLOSEOUT (TARGET 3)", f"At/above {closeout_ext:.3f} extension; close remaining position."
        if last_price >= t2:
            return "TRIM #2 (TARGET 2)", "At/above 1.000 measured move; take 2nd profit and trail runner to Target 3."
        if last_price >= t1:
            return "TRIM #1 (TARGET 1)", "At/above 0.618 extension; take 1st profit and move stop to breakeven."
        if mode == "ETF (90% Sleeve)" and hs == "BROKEN":
            return "STAND ASIDE (HEALTH BROKEN)", "Trend Health is BROKEN; defer buys to MP cash-park rules."
        if inv_786 <= last_price <= buy_618:
            if mode == "ETF (90% Sleeve)" and hs == "STRETCHED":
                return "PACE / HALF-TRANCHE", "Inside 0.618 pullback, but Health is STRETCHED — split entry."
            return "PULLBACK BUY ZONE", "Inside 0.618 retracement zone; pace staged entry."
        return "HOLD / TRAIL", "Between entry zone and Target 1 (0.618 ext); manage with stops."

    # Bearish / reverse side
    sell_618 = levels["Sell / Exit Bounce (0.618 Retrace)"]
    reclaim_786 = levels["Reclaim / Cancel Sell (0.786 Retrace)"]
    d1 = levels["Downside T1 (0.618 Ext)"]
    d2 = levels["Downside T2 (1.000 Ext)"]
    d3 = levels[f"Downside T3 ({closeout_ext:.3f} Ext)"]

    if last_price >= reclaim_786:
        return "STAND ASIDE / RECLAIM", "Price reclaimed 0.786 bounce level; cancel bearish/exit-rally bias."
    if last_price >= sell_618:
        return "SELL RALLY / EXIT LONG", "At 0.618 bounce resistance; exit stuck longs or scale short risk."
    if last_price <= d3:
        return "COVER / HARVEST T3", f"Reached {closeout_ext:.3f} downside extension; avoid chasing capitulation."
    if last_price <= d2:
        return "TRIM SHORT T2", "At 1.000 downside move; lock second leg and trail stop."
    if last_price <= d1:
        return "TRIM SHORT T1", "At 0.618 downside extension; take initial profit."
    return "WEAK / DEFENSIVE", "Below bounce resistance; avoid fresh long entries."


def build_fib_chart(
    ticker: str,
    df: pd.DataFrame,
    a_idx: int,
    b_idx: int,
    c_idx: int,
    direction: str,
    levels: Dict[str, float],
) -> go.Figure:
    idx = df.index
    is_bearish = direction.lower().startswith("bear")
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

    y_a = float(df["High"].iloc[a_idx] if is_bearish else df["Low"].iloc[a_idx])
    y_b = float(df["Low"].iloc[b_idx] if is_bearish else df["High"].iloc[b_idx])
    y_c = float(df["High"].iloc[c_idx] if is_bearish else df["Low"].iloc[c_idx])

    fig.add_trace(
        go.Scatter(
            x=[idx[a_idx], idx[b_idx], idx[c_idx]],
            y=[y_a, y_b, y_c],
            mode="lines+markers+text",
            text=["A", "B", "C"],
            textposition="top center",
            line=dict(color="#1f77b4", width=2, dash="dash"),
            name="A-B-C Pivots",
        )
    )

    colors = ["#2ca02c", "#d62728", "#ff7f0e", "#1f77b4", "#9467bd"]
    for i, (label, val) in enumerate(levels.items()):
        fig.add_hline(
            y=val,
            line_dash="dot",
            line_color=colors[i % len(colors)],
            annotation_text=f"{label}: ${val:.2f}",
            annotation_position="right",
        )

    fig.update_layout(
        title=f"{ticker} — 1Y A-B-C Levels ({direction})",
        xaxis_rangeslider_visible=False,
        height=540,
        template="plotly_white",
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="Fibonacci Pacing & Exits (fib.py)", layout="wide")
    st.title("Fibonacci Pacing & Exit Playbook (`fib.py`)")
    st.caption(
        f"Baseline ${PORTFOLIO_VALUE:,.0f} | "
        f"ETF Sleeve: {ETF_SLEEVE_PCT*100:.0f}% | Swing Sleeve: {SWING_SLEEVE_PCT*100:.0f}% | "
        "Standalone app (run alongside app.py; does not overwrite MP weights)"
    )

    cfg = th.load_config("config.json")
    universe = cfg.get("watchlist_universe", {})
    health_cfg = cfg.get("trend_health", {})
    etf_tickers = list(universe.keys()) if universe else ["VUG", "VTV", "SCHD", "IAU", "SGOV"]

    st.sidebar.header("Sleeve, Direction & Targets")
    mode = st.sidebar.radio("Sleeve", ["ETF (90% Sleeve)", "Stock / Swing (10% Sleeve)"], index=0)
    direction = st.sidebar.radio(
        "Structure Side",
        ["Bullish (Buy / Trim)", "Bearish (Sell Rally / Reverse)"],
        index=0,
    )
    closeout_ext = st.sidebar.selectbox("Target 3 Closeout Extension", [1.618, 1.272, 2.000], index=0)
    mono_badges = st.sidebar.checkbox("High-Contrast / Print Badges", value=False)
    fractal_lb = st.sidebar.slider("Pivot Lookback (Bars)", 4, 20, 8, 1)

    if mode == "ETF (90% Sleeve)":
        symbol = st.sidebar.selectbox(
            "Config ETF",
            etf_tickers,
            index=etf_tickers.index("VUG") if "VUG" in etf_tickers else 0,
        )
    else:
        symbol = (st.sidebar.text_input("Stock or Swing Ticker", value="QQQ").strip().upper()) or "QQQ"

    fetch_set = tuple(dict.fromkeys([symbol, "SPY", "RSP", "HYG", "TLT", "LQD", "IEF"]))
    data_map = fetch_ohlc_1y(fetch_set)
    df = data_map.get(symbol)
    if df is None or df.empty or "Close" not in df.columns:
        st.warning(f"No 1-year OHLC data returned for {symbol}.")
        return

    auto_a, auto_b, auto_c = detect_abc_pivots(df, direction=direction, lookback=fractal_lb)
    n_bars = len(df)

    st.sidebar.subheader("A–B–C Pivot Override")
    if st.sidebar.checkbox("Manual A / B / C Bar Indices", value=False):
        a_idx = st.sidebar.slider("A", 0, n_bars - 3, auto_a)
        b_idx = st.sidebar.slider("B", a_idx + 1, n_bars - 2, max(a_idx + 1, auto_b))
        c_idx = st.sidebar.slider("C", b_idx + 1, n_bars - 1, max(b_idx + 1, auto_c))
    else:
        a_idx, b_idx, c_idx = auto_a, auto_b, auto_c

    is_bearish = direction.lower().startswith("bear")
    price_a = float(df["High"].iloc[a_idx] if is_bearish else df["Low"].iloc[a_idx])
    price_b = float(df["Low"].iloc[b_idx] if is_bearish else df["High"].iloc[b_idx])
    price_c = float(df["High"].iloc[c_idx] if is_bearish else df["Low"].iloc[c_idx])
    last_price = float(df["Close"].iloc[-1])

    levels = compute_fib_levels(price_a, price_b, price_c, direction=direction, closeout_ext=closeout_ext)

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

    call, note = pacing_guidance(
        mode=mode,
        direction=direction,
        last_price=last_price,
        price_c=price_c,
        levels=levels,
        closeout_ext=closeout_ext,
        health_state=health_state,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Last Close", f"${last_price:.2f}")
    m2.metric("A -> B -> C", f"${price_a:.2f} -> ${price_b:.2f} -> ${price_c:.2f}")
    m3.metric("Pacing / Exit Call", call)
    if health_state is not None:
        m4.metric("Trend Health", _format_badge(health_state, mono=mono_badges), f"Score: {health_score:.1f}")
    else:
        m4.metric("Sleeve Context", "10% Swing ($100k)", "Stops + trims")

    st.info(note)

    fig = build_fib_chart(symbol, df, a_idx, b_idx, c_idx, direction, levels)
    st.plotly_chart(fig, use_container_width=True)

    rows = [
        {
            "Level": k,
            "Price": f"${v:.2f}",
            "Dist vs Last (%)": f"{((v - last_price) / last_price) * 100:+.2f}%",
        }
        for k, v in levels.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
