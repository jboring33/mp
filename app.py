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
3. Asset Class Rotation Universe (sorted by lookback Momentum %):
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
            "asset_class": "Short-term t-bills",
            "name": "iShares 0-3 Month Treasury",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
        },
        "JAAA": {
            "asset_class": "Collateralized Loan Obligations",
            "name": "Janus Henderson AAA CLO",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
        },
        "LQD": {
            "asset_class": "Corporate Credit",
            "name": "iShares Inv. Grade Corp Bond",
            "benchmark": "INDEPENDENT",
            "profile": "Core",
        },
        "IEI": {
            "asset_class": "5-7 year t-bills",
            "name": "iShares 3-7 Year Treasury",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
        },
        "TIP": {
            "asset_class": "TIPS",
            "name": "iShares TIPS Bond ETF",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
        },
        "IAU": {
            "asset_class": "Metals",
            "name": "iShares Gold Trust",
            "benchmark": "INDEPENDENT",
            "profile": "Commodity",
        },
        "SCHD": {
            "asset_class": "Dividends",
            "name": "Schwab U.S. Dividend Equity",
            "benchmark": "SPY",
            "profile": "Core",
        },
        "VTV": {
            "asset_class": "Value",
            "name": "Vanguard Value ETF",
            "benchmark": "SPY",
            "profile": "Core",
        },
        "VUG": {
            "asset_class": "Growth",
            "name": "Vanguard Growth ETF",
            "benchmark": "QQQ",
            "profile": "High-Beta",
        },
    },
}


def load_config():
    """Loads settings from config.json or initializes defaults."""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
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


def evaluate_rotation_asset(
    ticker,
    info,
    daily_prices,
    daily_vols,
    asset_profiles,
    macro_statuses,
    vix_risk_off,
):
    """Audits an individual rotation asset class with asset-class-specific filters."""
    asset_class = info.get("asset_class", info["name"])
    if ticker not in daily_prices.columns:
        return {
            "Asset Class": asset_class,
            "Ticker": ticker,
            "Name": info["name"],
            "Benchmark": info["benchmark"],
            "Status": "UNKNOWN",
            "Reason": "No Data",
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

    benchmark = info["benchmark"]
    profile_key = info.get("profile", "Core")
    profile_params = asset_profiles.get(
        profile_key, asset_profiles.get("Core", {})
    )

    max_dist_pct = profile_params.get("max_dist_50sma_pct", 7.0)
    rvol_thresh = profile_params.get("rvol_threshold", 1.1)

    bench_status = macro_statuses.get(benchmark, "RISK-ON 🟢")

    if ("RISK-OFF" in bench_status or vix_risk_off) and benchmark != "INDEPENDENT":
        return {
            "Asset Class": asset_class,
            "Ticker": ticker,
            "Name": info["name"],
            "Benchmark": benchmark,
            "Price": f"${curr_price:.2f}",
            "20 EMA": f"${ema20:.2f}",
            "Status": "SIDELINES 💵",
            "Action": "Rotate to T-Bills / CLOs",
            "Reason": f"Governing Index ({benchmark}) or VIX is Risk-Off",
        }

    if curr_price < ema20:
        return {
            "Asset Class": asset_class,
            "Ticker": ticker,
            "Name": info["name"],
            "Benchmark": benchmark,
            "Price": f"${curr_price:.2f}",
            "20 EMA": f"${ema20:.2f}",
            "Status": "SELL 🔴",
            "Action": "Exit / Reduce Allocation",
            "Reason": "Price below daily 20 EMA trailing filter",
        }

    reasons = []
    is_hold = False

    dist_from_50 = ((curr_price - sma50) / sma50) * 100.0
    if dist_from_50 > max_dist_pct:
        is_hold = True
        reasons.append(
            f"Overextended ({dist_from_50:.1f}% > {max_dist_pct}% from 50 SMA)"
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
        action = "Caution / Await Confirmation"
        reason_str = "; ".join(reasons)
    else:
        status_label = "BUY 🟢"
        action = "Active Rotation Candidate"
        reason_str = "All Macro & Trend Criteria Satisfied"

    return {
        "Asset Class": asset_class,
        "Ticker": ticker,
        "Name": info["name"],
        "Benchmark": benchmark,
        "Price": f"${curr_price:.2f}",
        "20 EMA": f"${ema20:.2f}",
        "Status": status_label,
        "Action": action,
        "Reason": reason_str,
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
        note = "Multiple risk-off signals or elevated VIX → prioritize Short-term t-bills, Collateralized Loan Obligations, & TIPS."
    elif risk_off_count == 1 or caution_count >= 2 or credit_bearish:
        equity_target = "50–60%"
        stance = "Cautious / Transitional"
        note = "Mixed or deteriorating signals → favor Dividends, Value, Metals, & Corporate Credit."
    elif risk_on_count >= 2 and not credit_bearish:
        equity_target = "70–80%"
        stance = "Constructive"
        note = "Broad risk-on confirmation with healthy credit → allow fuller Growth, Value, & Dividend exposure."
    else:
        equity_target = "55–65%"
        stance = "Neutral / Watchful"
        note = "No clear regime dominance → stay balanced across core fixed income and equities."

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

    with col5:
        st.metric(
            label="Credit Appetite (HYG / TLT)",
            value=f"{hyg_tlt['ratio']}",
            delta=f"20D ROC: {hyg_tlt['roc_20']}%",
        )
        st.markdown(f"**Flow:** `{hyg_tlt['signal']}`  \n*(High-Yield vs Treasuries)*")

    st.markdown("---")

    # ------------------------------------------------------------------
    # Allocation Guidance (Conservative Retired Investor)
    # ------------------------------------------------------------------
    equity_target, stance, note = get_allocation_guidance(
        macro_statuses, vix_risk_off, hyg_tlt["signal"]
    )

    st.subheader("🎯 Conservative Allocation Guidance (Weekly)")
    guide_col1, guide_col2, guide_col3 = st.columns(3)
    with guide_col1:
        st.metric("Suggested Equity Target", equity_target)
    with guide_col2:
        st.metric("Overall Stance", stance)
    with guide_col3:
        st.info(note)

    st.caption(
        "Guidance is designed for a conservative, retired investor focused on protecting principal "
        "while still participating in confirmed uptrends. Fixed income / T-Bills / gold make up the remainder."
    )

    st.markdown("---")

    # ------------------------------------------------------------------
    # 3. Asset Class Rotation Candidates
    # ------------------------------------------------------------------
    st.subheader("3. Asset Class Rotation Candidates")
    sort_by = st.radio(
        "Sort table by:",
        ["Momentum (%) (Highest First)", "Rotation List Order (1–9)"],
        horizontal=True,
    )
    st.caption(
        "Target rotation asset classes: Short-term t-bills, Collateralized Loan Obligations, "
        "Corporate Credit, 5-7 year t-bills, TIPS, Metals, Dividends, Value, Growth."
    )

    results = []
    for ticker, info in watchlist_universe.items():
        res = evaluate_rotation_asset(
            ticker,
            info,
            daily_prices,
            daily_vols,
            updated_profiles,
            macro_statuses,
            vix_risk_off,
        )
        if (
            ticker in daily_prices.columns
            and len(daily_prices[ticker].dropna()) >= lookback
        ):
            roc = (
                (daily_prices[ticker].iloc[-1] - daily_prices[ticker].iloc[-lookback])
                / daily_prices[ticker].iloc[-lookback]
            ) * 100.0
            res["Momentum (%)"] = round(float(roc), 2)
        else:
            res["Momentum (%)"] = 0.0
        results.append(res)

    df_results = pd.DataFrame(results)

    if sort_by.startswith("Momentum") and "Momentum (%)" in df_results.columns:
        df_results = df_results.sort_values(by="Momentum (%)", ascending=False)

    cols = [
        "Asset Class", "Ticker", "Name", "Benchmark", "Price", "20 EMA",
        "Momentum (%)", "Status", "Action", "Reason",
    ]
    df_results = df_results[[c for c in cols if c in df_results.columns]]

    def style_status(val):
        if "BUY" in str(val):
            return "background-color: #d4edda; color: #155724; font-weight: bold;"
        elif "HOLD" in str(val):
            return "background-color: #fff3cd; color: #856404; font-weight: bold;"
        elif "SELL" in str(val):
            return "background-color: #f8d7da; color: #721c24; font-weight: bold;"
        elif "SIDELINES" in str(val):
            return "background-color: #cce5ff; color: #004085; font-weight: bold;"
        return ""

    styled_df = df_results.style.map(style_status, subset=["Status"])
    st.dataframe(styled_df, use_container_width=True)


if __name__ == "__main__":
    main()
