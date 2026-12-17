"""
Manage Portfolio (MP) - Institutional Flow & Asset Revesting Dashboard
---------------------------------------------------------------------
Framework: Python 3.11 + Streamlit
Built around a quantitative top-down asset revesting workflow:
1. Macro Market Gauges (SPY, QQQ, DIA, ^VIX) evaluated on WEEKLY trends
   (10-week EMA + slope) → three-state regime (RISK-ON / CAUTION / RISK-OFF)
2. Institutional Flow & Intermarket Ratio Engine:
  - Equal-Weighted vs Cap-Weighted (RSP/SPY)
  - Risk Appetite (XLY/XLP)
  - High-Beta vs Low-Vol (SPHB/SPLV)
  - Monetary Hedge (IAU/TLT)
  - Credit Risk Appetite (HYG/TLT)
3. Asset Class Rotation Queue (Ordered 1-9 Top-Down):
  1. Short-term t-bills
  2. Collateralized Loan Obligations
  3. Corporate Credit
  4. 5-7 year t-bills
  5. TIPS
  6. Metals
  7. Dividends
  8. Value
  9. Growth
4. Asset-Class-Specific Whipsaw Filters & Daily 20 EMA Trailing Stops.

Persistent state and scan universes are maintained via `config.json`.
"""

import json
import os
import pandas as pd
import streamlit as st
import yfinance as yf

CONFIG_FILE = "config.json"

ROTATION_ORDER = [
    "Short-term t-bills",
    "Collateralized Loan Obligations",
    "Corporate Credit",
    "5-7 year t-bills",
    "TIPS",
    "Metals",
    "Dividends",
    "Value",
    "Growth",
]

DEFAULT_CONFIG = {
    "whipsaw_params": {
        "vix_warning_level": 22.0,
        "momentum_lookback_days": 63,
    },
    "asset_profiles": {
        "Defensive": {"max_dist_50sma_pct": 5.0, "rvol_threshold": 0.9},
        "Core": {"max_dist_50sma_pct": 7.0, "rvol_threshold": 1.1},
        "High-Beta": {"max_dist_50sma_pct": 12.0, "rvol_threshold": 1.3},
        "Commodity": {"max_dist_50sma_pct": 10.0, "rvol_threshold": 1.0},
    },
    "watchlist_universe": {
        "SGOV": {
            "priority": 1,
            "asset_class": "Short-term t-bills",
            "name": "iShares 0-3 Month Treasury",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
            "min_regime": "ANY",
        },
        "JAAA": {
            "priority": 2,
            "asset_class": "Collateralized Loan Obligations",
            "name": "Janus Henderson AAA CLO",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
            "min_regime": "ANY",
        },
        "LQD": {
            "priority": 3,
            "asset_class": "Corporate Credit",
            "name": "iShares Inv. Grade Corp Bond",
            "benchmark": "INDEPENDENT",
            "profile": "Core",
            "min_regime": "CREDIT_OK",
        },
        "IEI": {
            "priority": 4,
            "asset_class": "5-7 year t-bills",
            "name": "iShares 3-7 Year Treasury",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
            "min_regime": "ANY",
        },
        "TIP": {
            "priority": 5,
            "asset_class": "TIPS",
            "name": "iShares TIPS Bond ETF",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
            "min_regime": "ANY",
        },
        "IAU": {
            "priority": 6,
            "asset_class": "Metals",
            "name": "iShares Gold Trust",
            "benchmark": "INDEPENDENT",
            "profile": "Commodity",
            "min_regime": "ANY",
        },
        "SCHD": {
            "priority": 7,
            "asset_class": "Dividends",
            "name": "Schwab U.S. Dividend Equity",
            "benchmark": "SPY",
            "profile": "Core",
            "min_regime": "EQUITY_CAUTIOUS",
        },
        "VTV": {
            "priority": 8,
            "asset_class": "Value",
            "name": "Vanguard Value ETF",
            "benchmark": "SPY",
            "profile": "Core",
            "min_regime": "EQUITY_CAUTIOUS",
        },
        "VUG": {
            "priority": 9,
            "asset_class": "Growth",
            "name": "Vanguard Growth ETF",
            "benchmark": "QQQ",
            "profile": "High-Beta",
            "min_regime": "EQUITY_RISK_ON",
        },
    },
}


def load_config():
    """Loads settings from config.json or initializes defaults."""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                loaded = json.load(f)
            # Ensure only the 9 requested asset classes are used
            valid_tickers = set(DEFAULT_CONFIG["watchlist_universe"].keys())
            loaded_universe = loaded.get("watchlist_universe", {})
            if set(loaded_universe.keys()) != valid_tickers:
                loaded["watchlist_universe"] = DEFAULT_CONFIG["watchlist_universe"]
            return loaded
        except Exception:
            return DEFAULT_CONFIG
    return DEFAULT_CONFIG


def save_config(config_data):
    """Persists current state to config.json."""
    with open(CONFIG_FILE, "w") as f:
        json.dump(config_data, f, indent=4)


@st.cache_data(ttl=300)
def fetch_market_data(tickers):
    """Downloads daily and weekly price/volume data via yfinance."""
    all_tickers = list(
        set(
            tickers
            + [
                "SPY", "QQQ", "DIA", "^VIX",
                "RSP", "XLY", "XLP", "SPHB", "SPLV",
                "IWM", "IAU", "TLT", "HYG",
            ]
        )
    )

    d_data = yf.download(
        all_tickers, period="1y", interval="1d", auto_adjust=True, progress=False
    )
    w_data = yf.download(
        all_tickers, period="2y", interval="1wk", auto_adjust=True, progress=False
    )

    if isinstance(d_data.columns, pd.MultiIndex):
        daily_close = d_data["Close"]
        daily_vol = d_data["Volume"]
        weekly_close = w_data["Close"]
    else:
        daily_close = d_data[["Close"]]
        daily_vol = d_data[["Volume"]]
        weekly_close = w_data[["Close"]]
        daily_close.columns = all_tickers
        daily_vol.columns = all_tickers
        weekly_close.columns = all_tickers

    return (
        daily_close.dropna(how="all"),
        daily_vol.dropna(how="all"),
        weekly_close.dropna(how="all"),
    )


def evaluate_macro_gauge_weekly(weekly_prices, benchmark_ticker, vix_level, vix_threshold=22.0):
    """
    Three-state weekly regime for low-turnover decision making.

    RISK-ON  🟢 : Price > 10-wk EMA  AND  10-wk EMA is rising
    CAUTION  🟡 : Price > 10-wk EMA  but EMA is flat/falling  OR  price is close to EMA
    RISK-OFF 🔴 : Price < 10-wk EMA   (or VIX is elevated)
    """
    if benchmark_ticker not in weekly_prices.columns:
        return "RISK-OFF 🔴", 0.0, 0.0, 0.0

    w_series = weekly_prices[benchmark_ticker].dropna()
    if len(w_series) < 12:
        return "RISK-OFF 🔴", 0.0, 0.0, 0.0

    curr_price = w_series.iloc[-1]
    ema10_series = w_series.ewm(span=10, adjust=False).mean()
    ema10 = ema10_series.iloc[-1]
    prev_ema10 = ema10_series.iloc[-2]

    dist_pct = abs(curr_price - ema10) / ema10 * 100

    if vix_level >= vix_threshold:
        status = "RISK-OFF 🔴"
    elif curr_price < ema10:
        status = "RISK-OFF 🔴"
    elif curr_price >= ema10 and ema10 > prev_ema10 and dist_pct > 0.8:
        status = "RISK-ON 🟢"
    else:
        status = "CAUTION 🟡"

    return status, curr_price, ema10, prev_ema10


def evaluate_ratio_pair(daily_prices, num_ticker, den_ticker, lookback=20):
    """Evaluates an intermarket ratio pair (Numerator / Denominator)."""
    if (
        num_ticker not in daily_prices.columns
        or den_ticker not in daily_prices.columns
    ):
        return {"ratio": 0.0, "roc_20": 0.0, "signal": "N/A"}

    ratio_series = (
        daily_prices[num_ticker].dropna() / daily_prices[den_ticker].dropna()
    ).dropna()

    if len(ratio_series) < lookback + 5:
        return {"ratio": 0.0, "roc_20": 0.0, "signal": "N/A"}

    curr_ratio = ratio_series.iloc[-1]
    prev_ratio = ratio_series.iloc[-lookback]
    roc_20 = ((curr_ratio - prev_ratio) / prev_ratio) * 100.0

    ema20 = ratio_series.ewm(span=20, adjust=False).mean().iloc[-1]
    signal = "BULLISH 🟢" if curr_ratio >= ema20 else "BEARISH 🔴"

    return {
        "ratio": round(float(curr_ratio), 4),
        "roc_20": round(float(roc_20), 2),
        "signal": signal,
    }


def is_safe_for_asset_class(
    info, macro_statuses, vix_risk_off, hyg_tlt_signal, xly_xlp_signal, sphb_splv_signal
):
    """
    Determines whether Section 2 / macro signals clear an asset class
    for rotation once its own trend/filter criteria are met.
    """
    gate = info.get("min_regime", "ANY")
    credit_ok = "BULLISH" in hyg_tlt_signal
    risk_appetite_ok = ("BULLISH" in xly_xlp_signal) or ("BULLISH" in sphb_splv_signal)

    risk_off_count = sum(1 for s in macro_statuses.values() if "RISK-OFF" in s)
    risk_on_count = sum(1 for s in macro_statuses.values() if "RISK-ON" in s)

    if gate == "ANY":
        return True, "Defensive / hedge bucket available across regimes"

    if gate == "CREDIT_OK":
        if vix_risk_off:
            return False, "VIX elevated — hold off adding corporate credit"
        if not credit_ok:
            return False, "HYG/TLT bearish — wait for credit appetite confirmation"
        return True, "Credit signal (HYG/TLT) supportive"

    if gate == "EQUITY_CAUTIOUS":
        if vix_risk_off or risk_off_count >= 2:
            return False, "Macro / VIX risk-off — stay in cash-like, T-bills, or CLOs"
        return True, "Macro regime permits selective defensive/value equity rotation"

    if gate == "EQUITY_RISK_ON":
        bench = info.get("benchmark", "QQQ")
        bench_ok = "RISK-ON" in macro_statuses.get(bench, "")
        if vix_risk_off or risk_off_count >= 1:
            return False, f"Macro/VIX not risk-on — keep Growth on hold"
        if not (bench_ok and credit_ok and risk_appetite_ok):
            return False, "Awaiting full confirmation from benchmark, credit, and risk appetite"
        return True, f"Full risk-on alignment ({bench}, credit, and risk appetite)"

    return True, "Signal check passed"


def evaluate_rotation_asset(
    ticker,
    info,
    daily_prices,
    daily_vols,
    asset_profiles,
    macro_statuses,
    vix_risk_off,
    hyg_tlt_signal,
    xly_xlp_signal,
    sphb_splv_signal,
):
    """Audits one of the 9 rotation asset classes in priority order."""
    priority = info.get("priority", 99)
    asset_class = info.get("asset_class", info["name"])

    if ticker not in daily_prices.columns:
        return {
            "Priority": priority,
            "Asset Class": asset_class,
            "Ticker": ticker,
            "Name": info["name"],
            "Signal Gate": "N/A",
            "Price": "—",
            "20 EMA": "—",
            "Status": "UNKNOWN",
            "Action": "No Data",
            "Reason": "Ticker data unavailable",
        }

    p_series = daily_prices[ticker].dropna()
    v_series = (
        daily_vols[ticker].dropna() if ticker in daily_vols.columns else None
    )

    curr_price = p_series.iloc[-1]
    ema20 = p_series.ewm(span=20, adjust=False).mean().iloc[-1]
    sma50 = (
        p_series.rolling(window=50).mean().iloc[-1]
        if len(p_series) >= 50
        else curr_price
    )

    profile_key = info.get("profile", "Core")
    profile_params = asset_profiles.get(
        profile_key, asset_profiles.get("Core", {})
    )
    max_dist_pct = profile_params.get("max_dist_50sma_pct", 7.0)
    rvol_thresh = profile_params.get("rvol_threshold", 1.1)

    safe_to_rotate, gate_reason = is_safe_for_asset_class(
        info,
        macro_statuses,
        vix_risk_off,
        hyg_tlt_signal,
        xly_xlp_signal,
        sphb_splv_signal,
    )
    gate_badge = "SAFE TO ROTATE 🟢" if safe_to_rotate else "WAIT / GATED ⏸️"

    if not safe_to_rotate:
        return {
            "Priority": priority,
            "Asset Class": asset_class,
            "Ticker": ticker,
            "Name": info["name"],
            "Signal Gate": gate_badge,
            "Price": f"${curr_price:.2f}",
            "20 EMA": f"${ema20:.2f}",
            "Status": "WAIT ⏸️",
            "Action": "Hold Higher-Priority Safe Buckets",
            "Reason": gate_reason,
        }

    if curr_price < ema20:
        return {
            "Priority": priority,
            "Asset Class": asset_class,
            "Ticker": ticker,
            "Name": info["name"],
            "Signal Gate": gate_badge,
            "Price": f"${curr_price:.2f}",
            "20 EMA": f"${ema20:.2f}",
            "Status": "SELL 🔴",
            "Action": "Below 20 EMA — Skip / Trim",
            "Reason": "Price below daily 20 EMA trailing filter",
        }

    reasons = [gate_reason]
    is_hold = False

    dist_from_50 = ((curr_price - sma50) / sma50) * 100.0
    if dist_from_50 > max_dist_pct:
        is_hold = True
        reasons.append(
            f"Extended ({dist_from_50:.1f}% > {max_dist_pct}% vs 50 SMA)"
        )

    if v_series is not None and len(v_series) >= 20 and profile_key != "Defensive":
        recent_vol = v_series.iloc[-1]
        vol_20_avg = v_series.tail(20).mean()
        rvol = recent_vol / vol_20_avg if vol_20_avg > 0 else 1.0
        if rvol < rvol_thresh:
            is_hold = True
            reasons.append(f"Low RVOL ({rvol:.2f}x < {rvol_thresh}x)")

    if is_hold:
        status_label = "HOLD 🟡"
        action = "Scale In Slowly / Await Pullback"
    else:
        status_label = "ROTATE IN 🟢"
        action = "Eligible for Rotation"

    return {
        "Priority": priority,
        "Asset Class": asset_class,
        "Ticker": ticker,
        "Name": info["name"],
        "Signal Gate": gate_badge,
        "Price": f"${curr_price:.2f}",
        "20 EMA": f"${ema20:.2f}",
        "Status": status_label,
        "Action": action,
        "Reason": "; ".join(reasons),
    }


def get_allocation_guidance(macro_statuses, vix_risk_off, credit_signal):
    """
    Conservative retired-investor allocation guidance.
    Returns a recommended equity target range and a short rationale.
    """
    risk_off_count = sum(1 for s in macro_statuses.values() if "RISK-OFF" in s)
    caution_count = sum(1 for s in macro_statuses.values() if "CAUTION" in s)
    risk_on_count = sum(1 for s in macro_statuses.values() if "RISK-ON" in s)

    credit_bearish = "BEARISH" in credit_signal

    if vix_risk_off or risk_off_count >= 2:
        equity_target = "30–40%"
        stance = "Defensive"
        note = "Prioritize top-of-list defensive buckets (Short-term t-bills, Collateralized Loan Obligations, 5-7 year t-bills, TIPS)."
    elif risk_off_count == 1 or caution_count >= 2 or credit_bearish:
        equity_target = "50–60%"
        stance = "Cautious / Transitional"
        note = "Step down the priority list into Corporate Credit, Metals, Dividends, and Value as signals clear."
    elif risk_on_count >= 2 and not credit_bearish:
        equity_target = "70–80%"
        stance = "Constructive"
        note = "Broad risk-on confirmation allows rotating further down the queue into Dividends, Value, and Growth."
    else:
        equity_target = "55–65%"
        stance = "Neutral / Watchful"
        note = "Stay anchored in higher-priority fixed income/income buckets and add equities selectively."

    return equity_target, stance, note


# -------------------------------------------------------------------------
# Streamlit Interface
# -------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Manage Portfolio (MP)", layout="wide")
    st.title("📈 Manage Portfolio (MP) — Asset Revesting Dashboard")

    config = load_config()
    w_params = config.get("whipsaw_params", DEFAULT_CONFIG["whipsaw_params"])
    asset_profiles = config.get("asset_profiles", DEFAULT_CONFIG["asset_profiles"])
    watchlist_universe = config.get(
        "watchlist_universe", DEFAULT_CONFIG["watchlist_universe"]
    )

    st.sidebar.header("⚙️ Institutional Risk & VIX Thresholds")
    vix_thresh = st.sidebar.slider(
        "VIX Risk Threshold",
        15.0, 40.0,
        float(w_params["vix_warning_level"]),
        1.0,
    )
    lookback = st.sidebar.slider(
        "Momentum Lookback (Days)",
        20, 126,
        int(w_params.get("momentum_lookback_days", 63)),
        1,
    )

    st.sidebar.markdown("---")
    st.sidebar.header("🛡️ Asset-Class Profile Thresholds")

    updated_profiles = {}
    for profile_name, p_vals in asset_profiles.items():
        st.sidebar.subheader(f"{profile_name} Profile")
        max_d = st.sidebar.slider(
            f"[{profile_name}] Max Dist 50 SMA (%)",
            2.0, 20.0,
            float(p_vals["max_dist_50sma_pct"]),
            0.5,
        )
        r_vol = st.sidebar.slider(
            f"[{profile_name}] Min RVOL",
            0.5, 2.5,
            float(p_vals["rvol_threshold"]),
            0.1,
        )
        updated_profiles[profile_name] = {
            "max_dist_50sma_pct": max_d,
            "rvol_threshold": r_vol,
        }

    updated_w_params = {
        "vix_warning_level": vix_thresh,
        "momentum_lookback_days": lookback,
    }

    if updated_w_params != w_params or updated_profiles != asset_profiles:
        config["whipsaw_params"] = updated_w_params
        config["asset_profiles"] = updated_profiles
        save_config(config)

    all_tickers = list(watchlist_universe.keys())
    daily_prices, daily_vols, weekly_prices = fetch_market_data(all_tickers)

    vix_level = (
        daily_prices["^VIX"].iloc[-1] if "^VIX" in daily_prices.columns else 15.0
    )
    vix_risk_off = vix_level >= vix_thresh

    # ------------------------------------------------------------------
    # 1. Macro Environment Gauges (Weekly three-state regime)
    # ------------------------------------------------------------------
    st.subheader(
        "1. U.S. Macro Market Gauges (Weekly Trend Smoothing — Low Turnover Engine)"
    )
    col_vix, col_spy, col_qqq, col_dia = st.columns(4)

    spy_status, spy_p, spy_e, _ = evaluate_macro_gauge_weekly(
        weekly_prices, "SPY", vix_level, vix_thresh
    )
    qqq_status, qqq_p, qqq_e, _ = evaluate_macro_gauge_weekly(
        weekly_prices, "QQQ", vix_level, vix_thresh
    )
    dia_status, dia_p, dia_e, _ = evaluate_macro_gauge_weekly(
        weekly_prices, "DIA", vix_level, vix_thresh
    )

    macro_statuses = {"SPY": spy_status, "QQQ": qqq_status, "DIA": dia_status}

    with col_vix:
        vix_color = "off" if not vix_risk_off else "inverse"
        st.metric(
            label="CBOE Volatility Index (^VIX)",
            value=f"{vix_level:.2f}",
            delta="NORMAL (Risk-On)" if not vix_risk_off else "ELEVATED (Risk-Off)",
            delta_color=vix_color,
        )
        st.markdown(
            f"**VIX Trigger:** `{'SPIKE > ' + str(vix_thresh) + ' → SIDELINES' if vix_risk_off else 'Normal Range'}`"
        )

    with col_spy:
        st.metric(
            label="S&P 500 (SPY)",
            value=f"${spy_p:.2f}",
            delta=f"10-Wk EMA: ${spy_e:.2f}",
        )
        st.markdown(f"**Weekly Macro Status:** `{spy_status}`")

    with col_qqq:
        st.metric(
            label="Nasdaq 100 (QQQ)",
            value=f"${qqq_p:.2f}",
            delta=f"10-Wk EMA: ${qqq_e:.2f}",
        )
        st.markdown(f"**Weekly Macro Status:** `{qqq_status}`")

    with col_dia:
        st.metric(
            label="Dow Jones (DIA)",
            value=f"${dia_p:.2f}",
            delta=f"10-Wk EMA: ${dia_e:.2f}",
        )
        st.markdown(f"**Weekly Macro Status:** `{dia_status}`")

    st.markdown("---")

    # ------------------------------------------------------------------
    # 2. Institutional Money Flow & Intermarket Ratio Engine
    # ------------------------------------------------------------------
    st.subheader("2. Institutional Money Flow & Intermarket Ratio Engine")
    st.caption(
        "Tracks real capital rotation, market breadth, risk sentiment, and credit conditions."
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    rsp_spy = evaluate_ratio_pair(daily_prices, "RSP", "SPY")
    xly_xlp = evaluate_ratio_pair(daily_prices, "XLY", "XLP")
    sphb_splv = evaluate_ratio_pair(daily_prices, "SPHB", "SPLV")
    iau_tlt = evaluate_ratio_pair(daily_prices, "IAU", "TLT")
    hyg_tlt = evaluate_ratio_pair(daily_prices, "HYG", "TLT")

    with col1:
        st.metric(
            label="Market Breadth (RSP / SPY)",
            value=f"{rsp_spy['ratio']}",
            delta=f"20D ROC: {rsp_spy['roc_20']}%",
        )
        st.markdown(f"**Flow:** `{rsp_spy['signal']}`  \n*(Equal-Weight vs Cap-Weight)*")

    with col2:
        st.metric(
            label="Risk Appetite (XLY / XLP)",
            value=f"{xly_xlp['ratio']}",
            delta=f"20D ROC: {xly_xlp['roc_20']}%",
        )
        st.markdown(f"**Flow:** `{xly_xlp['signal']}`  \n*(Discretionary vs Staples)*")

    with col3:
        st.metric(
            label="Beta Profile (SPHB / SPLV)",
            value=f"{sphb_splv['ratio']}",
            delta=f"20D ROC: {sphb_splv['roc_20']}%",
        )
        st.markdown(f"**Flow:** `{sphb_splv['signal']}`  \n*(High Beta vs Low Vol)*")

    with col4:
        st.metric(
            label="Monetary Hedge (IAU / TLT)",
            value=f"{iau_tlt['ratio']}",
            delta=f"20D ROC: {iau_tlt['roc_20']}%",
        )
        st.markdown(f"**Flow:** `{iau_tlt['signal']}`  \n*(Gold vs Bonds)*")
