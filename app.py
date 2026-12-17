"""
Manage Portfolio (MP) - Long-Term Flow & Asset Revesting Dashboard
------------------------------------------------------------------
Framework: Python 3.11 + Streamlit
Built around a quantitative top-down asset revesting workflow for longer-term investors:
1. Macro Market Gauges (SPY, QQQ, DIA, ^VIX) evaluated on WEEKLY trends
   (10-week EMA + slope) -> three-state regime (RISK-ON / CAUTION / RISK-OFF)
2. Institutional Flow & Intermarket Ratio Engine:
  - Equal-Weighted vs Cap-Weighted (RSP/SPY)
  - Risk Appetite (XLY/XLP)
  - High-Beta vs Low-Vol (SPHB/SPLV)
  - Monetary Hedge (IAU/TLT)
  - Credit Risk Appetite (HYG/TLT)
  - IG Credit Spread Proxy (LQD/IEF) & CLO vs. IG Relative Spread (JAAA/LQD)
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
4. Long-term signal-gated rotation eligibility, 20/50 & 50/200 crossovers, yield,
   and estimated total return (annualized run-rate default).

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
        "vix_warning_level": 24.0,
        "momentum_lookback_days": 126,
    },
    "asset_profiles": {
        "Defensive": {"max_dist_50sma_pct": 6.0, "rvol_threshold": 0.8},
        "Core": {"max_dist_50sma_pct": 10.0, "rvol_threshold": 1.0},
        "High-Beta": {"max_dist_50sma_pct": 15.0, "rvol_threshold": 1.1},
        "Commodity": {"max_dist_50sma_pct": 12.0, "rvol_threshold": 0.9},
    },
    "watchlist_universe": {
        "SGOV": {
            "priority": 1,
            "asset_class": "Short-term t-bills",
            "name": "iShares 0-3 Month Treasury",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
            "min_regime": "ANY",
            "pa_rule": "CASH_STABLE",
        },
        "JAAA": {
            "priority": 2,
            "asset_class": "Collateralized Loan Obligations",
            "name": "Janus Henderson AAA CLO",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
            "min_regime": "ANY",
            "pa_rule": "CASH_STABLE",
        },
        "LQD": {
            "priority": 3,
            "asset_class": "Corporate Credit",
            "name": "iShares Inv. Grade Corp Bond",
            "benchmark": "INDEPENDENT",
            "profile": "Core",
            "min_regime": "CREDIT_OK",
            "pa_rule": "SMA50_TREND",
        },
        "IEI": {
            "priority": 4,
            "asset_class": "5-7 year t-bills",
            "name": "iShares 3-7 Year Treasury",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
            "min_regime": "ANY",
            "pa_rule": "SMA50_TREND",
        },
        "TIP": {
            "priority": 5,
            "asset_class": "TIPS",
            "name": "iShares TIPS Bond ETF",
            "benchmark": "INDEPENDENT",
            "profile": "Defensive",
            "min_regime": "ANY",
            "pa_rule": "SMA50_TREND",
        },
        "IAU": {
            "priority": 6,
            "asset_class": "Metals",
            "name": "iShares Gold Trust",
            "benchmark": "INDEPENDENT",
            "profile": "Commodity",
            "min_regime": "ANY",
            "pa_rule": "SMA200_TREND",
        },
        "SCHD": {
            "priority": 7,
            "asset_class": "Dividends",
            "name": "Schwab U.S. Dividend Equity",
            "benchmark": "SPY",
            "profile": "Core",
            "min_regime": "EQUITY_CAUTIOUS",
            "pa_rule": "SMA200_TREND",
        },
        "VTV": {
            "priority": 8,
            "asset_class": "Value",
            "name": "Vanguard Value ETF",
            "benchmark": "SPY",
            "profile": "Core",
            "min_regime": "EQUITY_CAUTIOUS",
            "pa_rule": "SMA200_TREND",
        },
        "VUG": {
            "priority": 9,
            "asset_class": "Growth",
            "name": "Vanguard Growth ETF",
            "benchmark": "QQQ",
            "profile": "High-Beta",
            "min_regime": "EQUITY_RISK_ON",
            "pa_rule": "SMA200_TREND",
        },
    },
}


def load_config():
    """Loads settings from config.json and merges missing default keys safely."""
    merged = {
        "whipsaw_params": dict(DEFAULT_CONFIG["whipsaw_params"]),
        "asset_profiles": {
            k: dict(v) for k, v in DEFAULT_CONFIG["asset_profiles"].items()
        },
        "watchlist_universe": {
            k: dict(v) for k, v in DEFAULT_CONFIG["watchlist_universe"].items()
        },
    }
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                if isinstance(loaded.get("whipsaw_params"), dict):
                    merged["whipsaw_params"].update(loaded["whipsaw_params"])
                if isinstance(loaded.get("asset_profiles"), dict):
                    for prof_name, prof_vals in loaded["asset_profiles"].items():
                        if isinstance(prof_vals, dict):
                            merged["asset_profiles"][prof_name] = {
                                **merged["asset_profiles"].get(prof_name, {}),
                                **prof_vals,
                            }
                valid_tickers = set(DEFAULT_CONFIG["watchlist_universe"].keys())
                loaded_universe = loaded.get("watchlist_universe", {})
                if (
                    isinstance(loaded_universe, dict)
                    and set(loaded_universe.keys()) == valid_tickers
                ):
                    for ticker, defaults in DEFAULT_CONFIG["watchlist_universe"].items():
                        user_item = loaded_universe.get(ticker, {})
                        if isinstance(user_item, dict):
                            merged["watchlist_universe"][ticker] = {
                                **defaults,
                                **user_item,
                            }
        except Exception:
            pass
    return merged


def save_config(config_data):
    """Persists current state to config.json."""
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=4)
    except Exception:
        pass


def _extract_field(df, field_name, tickers):
    """Extracts a 2D DataFrame of tickers for a given price/volume field."""
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = df.columns.get_level_values(0)
        lvl1 = df.columns.get_level_values(1)
        if field_name in lvl0:
            out = df[field_name]
        elif field_name in lvl1:
            out = df.xs(field_name, axis=1, level=1)
        else:
            return pd.DataFrame()
    else:
        if field_name in df.columns:
            out = df[[field_name]]
            if len(tickers) == 1:
                out.columns = tickers
        else:
            out = df

    if isinstance(out, pd.Series):
        out = out.to_frame()
    return out.dropna(how="all")


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_data(tickers):
    """Downloads daily and weekly price/volume data via yfinance."""
    all_tickers = sorted(
        list(
            set(
                list(tickers)
                + [
                    "SPY", "QQQ", "DIA", "^VIX",
                    "RSP", "XLY", "XLP", "SPHB", "SPLV",
                    "IWM", "IAU", "TLT", "HYG", "IEF",
                ]
            )
        )
    )

    d_data = yf.download(
        all_tickers, period="2y", interval="1d", auto_adjust=True, progress=False
    )
    w_data = yf.download(
        all_tickers, period="2y", interval="1wk", auto_adjust=True, progress=False
    )

    daily_close = _extract_field(d_data, "Close", all_tickers)
    daily_vol = _extract_field(d_data, "Volume", all_tickers)
    weekly_close = _extract_field(w_data, "Close", all_tickers)

    return daily_close, daily_vol, weekly_close


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_30d_yields(tickers):
    """Fetches yield metadata from yfinance for display in the rotation table."""
    yields_map = {}
    for t in tickers:
        formatted = "—"
        try:
            info = yf.Ticker(t).info or {}
            raw_yield = info.get("yield")
            if raw_yield is None:
                raw_yield = info.get("trailingAnnualDividendYield")
            if raw_yield is None:
                raw_yield = info.get("dividendYield")

            if raw_yield is not None and float(raw_yield) > 0:
                val = float(raw_yield)
                pct = val * 100.0 if val <= 0.35 else val
                formatted = f"{pct:.2f}%"
        except Exception:
            formatted = "—"
        yields_map[t] = formatted
    return yields_map


def _parse_yield_pct(yield_str):
    """Converts '4.85%' into float 4.85, or 0.0 if unavailable."""
    if not yield_str or yield_str == "—":
        return 0.0
    try:
        return float(str(yield_str).replace("%", "").strip())
    except ValueError:
        return 0.0


def compute_est_total_return(p_series, yield_str, lookback_days=126, mode="annualized"):
    """
    Estimates total return (%) = Yield component + Price return component.
    mode='annualized' -> annual yield % + annualized price return over `lookback_days`.
    mode='period' -> prorates yield to `lookback_days` and adds `lookback_days` price return.
    """
    if p_series is None or len(p_series) <= lookback_days:
        return "—"

    start_p = float(p_series.iloc[-lookback_days - 1])
    end_p = float(p_series.iloc[-1])
    if start_p <= 0:
        return "—"

    price_ret_pct = ((end_p - start_p) / start_p) * 100.0
    annual_yield_pct = _parse_yield_pct(yield_str)

    if mode == "annualized":
        annual_price_pct = price_ret_pct * (252.0 / float(lookback_days))
        est_pct = annual_yield_pct + annual_price_pct
        return f"{est_pct:+.2f}%"

    period_yield_pct = annual_yield_pct * (float(lookback_days) / 252.0)
    est_pct = period_yield_pct + price_ret_pct
    return f"{est_pct:+.2f}%"


def evaluate_macro_gauge_weekly(
    weekly_prices, benchmark_ticker, vix_level, vix_threshold=24.0
):
    """Three-state weekly regime with Red/Green dot indicators."""
    if weekly_prices.empty or benchmark_ticker not in weekly_prices.columns:
        return "RISK-OFF 🔴", 0.0, 0.0, 0.0

    w_series = weekly_prices[benchmark_ticker].dropna()
    if len(w_series) < 12:
        return "RISK-OFF 🔴", 0.0, 0.0, 0.0

    curr_price = float(w_series.iloc[-1])
    ema10_series = w_series.ewm(span=10, adjust=False).mean()
    ema10 = float(ema10_series.iloc[-1])
    prev_ema10 = float(ema10_series.iloc[-2])

    dist_pct = abs(curr_price - ema10) / ema10 * 100.0 if ema10 != 0 else 0.0

    if vix_level >= vix_threshold:
        status = "RISK-OFF 🔴"
    elif curr_price < ema10:
        status = "RISK-OFF 🔴"
    elif curr_price >= ema10 and ema10 > prev_ema10 and dist_pct > 0.8:
        status = "RISK-ON 🟢"
    else:
        status = "CAUTION 🔴"

    return status, curr_price, ema10, prev_ema10


def evaluate_ratio_pair(daily_prices, num_ticker, den_ticker, lookback=20):
    """Evaluates an intermarket ratio pair with Red/Green dot indicator."""
    if (
        daily_prices.empty
        or num_ticker not in daily_prices.columns
        or den_ticker not in daily_prices.columns
    ):
        return {"ratio": 0.0, "roc_20": 0.0, "signal": "BEARISH 🔴"}

    pair_df = daily_prices[[num_ticker, den_ticker]].dropna()
    if len(pair_df) < lookback + 5:
        return {"ratio": 0.0, "roc_20": 0.0, "signal": "BEARISH 🔴"}

    ratio_series = pair_df[num_ticker] / pair_df[den_ticker]
    curr_ratio = float(ratio_series.iloc[-1])
    prev_ratio = float(ratio_series.iloc[-lookback])
    roc_20 = ((curr_ratio - prev_ratio) / prev_ratio) * 100.0 if prev_ratio != 0 else 0.0

    ema20 = float(ratio_series.ewm(span=20, adjust=False).mean().iloc[-1])
    signal = "BULLISH 🟢" if curr_ratio >= ema20 else "BEARISH 🔴"

    return {
        "ratio": round(curr_ratio, 4),
        "roc_20": round(roc_20, 2),
        "signal": signal,
    }


def _detect_pair_crossover(fast_series, slow_series, lookback_window=10):
    """Detects whether a crossover occurred between fast_series and slow_series."""
    diff = (fast_series - slow_series).dropna()
    if len(diff) < 2:
        return "No Cross"

    recent = diff.tail(lookback_window + 1).values
    bull_cross = False
    bear_cross = False

    for i in range(1, len(recent)):
        prev_d = recent[i - 1]
        curr_d = recent[i]
        if prev_d <= 0 and curr_d > 0:
            bull_cross = True
        elif prev_d >= 0 and curr_d < 0:
            bear_cross = True

    if diff.iloc[-2] <= 0 and diff.iloc[-1] > 0:
        return "Bullish Cross Today"
    if diff.iloc[-2] >= 0 and diff.iloc[-1] < 0:
        return "Bearish Cross Today"
    if bull_cross and diff.iloc[-1] > 0:
        return f"Bullish Cross ({lookback_window}d)"
    if bear_cross and diff.iloc[-1] < 0:
        return f"Bearish Cross ({lookback_window}d)"
    return "No Cross"


def compute_moving_averages_and_crossovers(p_series, lookback_window=10):
    """Computes 20 EMA, 50 SMA, 200 SMA, 20/50 crossover, and 50/200 crossover."""
    ema20_val = float(p_series.ewm(span=20, adjust=False).mean().iloc[-1])
    ema20_str = f"${ema20_val:.2f}"

    if len(p_series) < 50:
        return ema20_str, "—", "—", "Insufficient (<50d)", "Insufficient (<50d)"

    sma50_series = p_series.rolling(window=50).mean()
    sma50_str = f"${float(sma50_series.iloc[-1]):.2f}"
    cross_20_50 = _detect_pair_crossover(
        p_series.rolling(window=20).mean(), sma50_series, lookback_window=lookback_window
    )

    if len(p_series) < 200:
        return ema20_str, sma50_str, "—", cross_20_50, "Insufficient (<200d)"

    sma200_series = p_series.rolling(window=200).mean()
    sma200_str = f"${float(sma200_series.iloc[-1]):.2f}"
    cross_50_200 = _detect_pair_crossover(
        sma50_series, sma200_series, lookback_window=lookback_window
    )

    return ema20_str, sma50_str, sma200_str, cross_20_50, cross_50_200


def evaluate_long_term_price_action(info, p_series, est_total_return_pct=None):
    """
    Evaluates long-term price action tailored to each asset class role:
    - CASH_STABLE: Cash-like/CLO stability check (no sharp price breakdown).
    - SMA50_TREND: Intermediate bond/credit trend check against 50 SMA.
    - SMA200_TREND: Secular trend check against 200 SMA for equities/metals.
    """
    rule = info.get("pa_rule", "SMA200_TREND")
    if p_series is None or len(p_series) < 20:
        return False, "Insufficient price history"

    curr_p = float(p_series.iloc[-1])

    if rule == "CASH_STABLE":
        # Check against a 63-day (~3-month) baseline so minor daily ticks don't trigger noise
        if len(p_series) >= 63:
            p63 = float(p_series.iloc[-63])
            if p63 > 0 and ((curr_p - p63) / p63) * 100.0 < -1.0:
                return False, "3-month principal pullback exceeds -1.0% threshold"
        return True, "Principal-stable cash/income profile"

    if rule == "SMA50_TREND":
        if len(p_series) < 50:
            return False, "Insufficient history (<50d) for intermediate trend"
        sma50 = float(p_series.rolling(window=50).mean().iloc[-1])
        if curr_p < sma50:
            return False, f"Price (${curr_p:.2f}) below 50 SMA (${sma50:.2f}) — intermediate downtrend"
        return True, f"Above 50 SMA (${sma50:.2f}) intermediate trend"

    # Default: SMA200_TREND for long-term equity & metals compounding
    if len(p_series) < 200:
        return False, "Insufficient history (<200d) for long-term trend"
    sma200 = float(p_series.rolling(window=200).mean().iloc[-1])
    if curr_p < sma200:
        return False, f"Price (${curr_p:.2f}) below 200 SMA (${sma200:.2f}) — below long-term trend"
    if est_total_return_pct is not None and est_total_return_pct < -5.0:
        return False, f"Weak annualized total return ({est_total_return_pct:+.2f}%)"
    return True, f"Above 200 SMA (${sma200:.2f}) long-term trend"


def is_safe_for_asset_class(
    info,
    macro_statuses,
    vix_risk_off,
    hyg_tlt_signal,
    ig_spread_signal,
    clo_vs_ig_signal,
    xly_xlp_signal,
    sphb_splv_signal,
    p_series=None,
    est_total_return_pct=None,
):
    """
    Combines per-asset-class long-term price action with macro and credit/flow signals.
    """
    pa_ok, pa_reason = evaluate_long_term_price_action(
        info, p_series, est_total_return_pct=est_total_return_pct
    )
    if not pa_ok:
        return False, pa_reason

    gate = info.get("min_regime", "ANY")
    asset_class = info.get("asset_class", "")
    credit_ok = ("BULLISH" in hyg_tlt_signal) and ("BULLISH" in ig_spread_signal)
    risk_appetite_ok = ("BULLISH" in xly_xlp_signal) or ("BULLISH" in sphb_splv_signal)
    risk_off_count = sum(1 for s in macro_statuses.values() if "RISK-OFF" in s)

    if gate == "ANY":
        if "Collateralized Loan Obligations" in asset_class:
            clo_note = (
                "JAAA/LQD bullish (favors floating-rate CLOs over IG credit)"
                if "BULLISH" in clo_vs_ig_signal
                else "JAAA/LQD bearish (IG credit holding up vs CLOs)"
            )
            return True, f"{pa_reason}; {clo_note}"
        return True, pa_reason

    if gate == "CREDIT_OK":
        if vix_risk_off:
            return False, f"{pa_reason}; VIX elevated — wait before adding corporate credit"
        if "BULLISH" not in ig_spread_signal:
            return False, f"{pa_reason}; LQD/IEF bearish — IG credit spreads widening"
        if "BULLISH" not in hyg_tlt_signal:
            return False, f"{pa_reason}; HYG/TLT bearish — credit appetite weak"
        return True, f"{pa_reason}; credit spreads supportive"

    if gate == "EQUITY_CAUTIOUS":
        if vix_risk_off or risk_off_count >= 2:
            return False, f"{pa_reason}; weekly macro/VIX defensive"
        return True, f"{pa_reason}; regime supports long-term defensive/value allocation"

    if gate == "EQUITY_RISK_ON":
        bench = info.get("benchmark", "QQQ")
        bench_ok = "RISK-ON" in macro_statuses.get(bench, "")
        if vix_risk_off or risk_off_count >= 1:
            return False, f"{pa_reason}; weekly macro/VIX not risk-on"
        if not (bench_ok and credit_ok and risk_appetite_ok):
            return False, f"{pa_reason}; awaiting benchmark, credit, and risk appetite confirmation"
        return True, f"{pa_reason}; long-term risk-on confirmed ({bench})"

    return True, pa_reason


def evaluate_rotation_asset(
    ticker,
    info,
    daily_prices,
    yields_map,
    macro_statuses,
    vix_risk_off,
    hyg_tlt_signal,
    ig_spread_signal,
    clo_vs_ig_signal,
    xly_xlp_signal,
    sphb_splv_signal,
    lookback_days=126,
    return_mode="annualized",
):
    """Audits one of the 9 rotation asset classes using only the Signal Gate."""
    priority = int(info.get("priority", 99))
    asset_class = str(info.get("asset_class", info.get("name", ticker)))
    name = info.get("name", ticker)
    yield_30d = yields_map.get(ticker, "—")

    if daily_prices.empty or ticker not in daily_prices.columns:
        return {
            "Priority": priority,
            "Asset Class": asset_class,
            "Ticker": ticker,
            "Name": name,
            "30 Day Yield": yield_30d,
            "Est. Total Return": "—",
            "Signal Gate": "N/A",
            "Price": "—",
            "20 EMA": "—",
            "50 SMA": "—",
            "200 SMA": "—",
            "20/50 Crossover": "N/A",
            "50/200 Crossover": "N/A",
            "Reason": "Ticker data unavailable",
        }

    p_series = daily_prices[ticker].dropna()
    if p_series.empty:
        return {
            "Priority": priority,
            "Asset Class": asset_class,
            "Ticker": ticker,
            "Name": name,
            "30 Day Yield": yield_30d,
            "Est. Total Return": "—",
            "Signal Gate": "N/A",
            "Price": "—",
            "20 EMA": "—",
            "50 SMA": "—",
            "200 SMA": "—",
            "20/50 Crossover": "N/A",
            "50/200 Crossover": "N/A",
            "Reason": "Empty price series",
        }

    curr_price = float(p_series.iloc[-1])
    ema20_str, sma50_str, sma200_str, cross_20_50, cross_50_200 = (
        compute_moving_averages_and_crossovers(p_series, lookback_window=10)
    )
    est_total_return = compute_est_total_return(
        p_series, yield_30d, lookback_days=lookback_days, mode=return_mode
    )
    est_ret_pct = None
    if est_total_return not in ("—", "N/A"):
        try:
            est_ret_pct = float(str(est_total_return).replace("%", "").strip())
        except ValueError:
            est_ret_pct = None

    safe_to_rotate, gate_reason = is_safe_for_asset_class(
        info,
        macro_statuses,
        vix_risk_off,
        hyg_tlt_signal,
        ig_spread_signal,
        clo_vs_ig_signal,
        xly_xlp_signal,
        sphb_splv_signal,
        p_series=p_series,
        est_total_return_pct=est_ret_pct,
    )
    gate_badge = "SAFE TO ROTATE" if safe_to_rotate else "WAIT / GATED"

    return {
        "Priority": priority,
        "Asset Class": asset_class,
        "Ticker": ticker,
        "Name": name,
        "30 Day Yield": yield_30d,
        "Est. Total Return": est_total_return,
        "Signal Gate": gate_badge,
        "Price": f"${curr_price:.2f}",
        "20 EMA": ema20_str,
        "50 SMA": sma50_str,
        "200 SMA": sma200_str,
        "20/50 Crossover": cross_20_50,
        "50/200 Crossover": cross_50_200,
        "Reason": gate_reason,
    }


def get_allocation_guidance(macro_statuses, vix_risk_off, credit_signal, ig_spread_signal):
    """Long-term conservative investor allocation guidance."""
    risk_off_count = sum(1 for s in macro_statuses.values() if "RISK-OFF" in s)
    caution_count = sum(1 for s in macro_statuses.values() if "CAUTION" in s)
    risk_on_count = sum(1 for s in macro_statuses.values() if "RISK-ON" in s)
    credit_bearish = ("BEARISH" in credit_signal) or ("BEARISH" in ig_spread_signal)

    if vix_risk_off or risk_off_count >= 2:
        return (
            "30–40%",
            "Defensive",
            "Anchor long-term capital in Short-term t-bills, Collateralized Loan Obligations, 5-7 year t-bills, and TIPS.",
        )
    if risk_off_count == 1 or caution_count >= 2 or credit_bearish:
        return (
            "50–60%",
            "Cautious / Transitional",
            "Gradually build positions in Corporate Credit (when spreads clear), Metals, Dividends, and Value.",
        )
    if risk_on_count >= 2 and not credit_bearish:
        return (
            "70–80%",
            "Constructive",
            "Long-term trend and credit health support fuller exposure across Dividends, Value, and Growth.",
        )
    return (
        "55–65%",
        "Neutral / Watchful",
        "Maintain a balanced long-term mix across durable income/treasury buckets and trend-confirmed equities.",
    )


def main():
    st.set_page_config(page_title="Manage Portfolio (MP)", layout="wide")
    st.title("Manage Portfolio (MP) — Long-Term Asset Revesting Dashboard")

    config = load_config()
    w_params = config["whipsaw_params"]
    asset_profiles = config["asset_profiles"]
    watchlist_universe = config["watchlist_universe"]

    # Sidebar controls
    st.sidebar.header("Long-Term Risk & VIX Thresholds")
    vix_thresh = st.sidebar.slider(
        "VIX Risk Threshold",
        15.0,
        40.0,
        float(w_params.get("vix_warning_level", 24.0)),
        1.0,
    )
    lookback = st.sidebar.slider(
        "Return / Trend Lookback (Days)",
        20,
        252,
        int(w_params.get("momentum_lookback_days", 126)),
        1,
    )

    if st.sidebar.button("Reset Config & Refresh Data"):
        if os.path.exists(CONFIG_FILE):
            try:
                os.remove(CONFIG_FILE)
            except Exception:
                pass
        st.cache_data.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.header("Asset-Class Profile Thresholds")

    updated_profiles = {}
    for profile_name, p_vals in asset_profiles.items():
        st.sidebar.subheader(f"{profile_name} Profile")
        max_d = st.sidebar.slider(
            f"[{profile_name}] Max Dist 50 SMA (%)",
            2.0,
            25.0,
            float(p_vals.get("max_dist_50sma_pct", 10.0)),
            0.5,
        )
        r_vol = st.sidebar.slider(
            f"[{profile_name}] Min RVOL",
            0.5,
            2.5,
            float(p_vals.get("rvol_threshold", 1.0)),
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
    with st.spinner("Fetching market data..."):
        daily_prices, _, weekly_prices = fetch_market_data(all_tickers)
        yields_map = fetch_30d_yields(all_tickers)

    if daily_prices.empty:
        st.warning(
            "Market data returned empty from Yahoo Finance. Click 'Reset Config & Refresh Data' in the sidebar to retry."
        )
        return

    vix_level = (
        float(daily_prices["^VIX"].dropna().iloc[-1])
        if "^VIX" in daily_prices.columns and not daily_prices["^VIX"].dropna().empty
        else 15.0
    )
    vix_risk_off = vix_level >= vix_thresh
    vix_dot = "🔴" if vix_risk_off else "🟢"

    # 1. Macro Environment Gauges
    st.subheader(
        "1. U.S. Macro Market Gauges (Weekly 10-EMA Regime — Long-Term Backdrop)"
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
        st.metric(
            label="CBOE Volatility Index (^VIX)",
            value=f"{vix_level:.2f}",
            delta="NORMAL (Risk-On)" if not vix_risk_off else "ELEVATED (Risk-Off)",
            delta_color="off" if not vix_risk_off else "inverse",
        )
        st.markdown(
            f"**Regime:** `{vix_dot} {'RISK-OFF' if vix_risk_off else 'RISK-ON'}`  \n*(Trigger: >= {vix_thresh})*"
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

    # 2. Institutional Money Flow & Intermarket Ratio Engine
    st.subheader("2. Institutional Money Flow & Intermarket Ratio Engine")
    st.caption(
        "Tracks structural capital flow, breadth, risk appetite, and credit spreads."
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    rsp_spy = evaluate_ratio_pair(daily_prices, "RSP", "SPY")
    xly_xlp = evaluate_ratio_pair(daily_prices, "XLY", "XLP")
    sphb_splv = evaluate_ratio_pair(daily_prices, "SPHB", "SPLV")
    iau_tlt = evaluate_ratio_pair(daily_prices, "IAU", "TLT")
    hyg_tlt = evaluate_ratio_pair(daily_prices, "HYG", "TLT")
    ig_spread = evaluate_ratio_pair(daily_prices, "LQD", "IEF")
    clo_vs_ig = evaluate_ratio_pair(daily_prices, "JAAA", "LQD")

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

    st.markdown("#### Credit Spread Indicators")
    sc1, sc2 = st.columns(2)
    with sc1:
        st.metric(
            label="IG Credit Spread Proxy (LQD / IEF)",
            value=f"{ig_spread['ratio']}",
            delta=f"20D ROC: {ig_spread['roc_20']}%",
        )
        st.markdown(
            f"**Spread Signal:** `{ig_spread['signal']}`  \n*(IG Corporate vs 7-10Y Treasuries)*"
        )
    with sc2:
        st.metric(
            label="CLO vs. IG Credit (JAAA / LQD)",
            value=f"{clo_vs_ig['ratio']}",
            delta=f"20D ROC: {clo_vs_ig['roc_20']}%",
        )
        st.markdown(
            f"**Relative Signal:** `{clo_vs_ig['signal']}`  \n*(AAA CLO vs IG Corporate)*"
        )

    st.markdown("---")

    # Allocation Guidance
    equity_target, stance, note = get_allocation_guidance(
        macro_statuses, vix_risk_off, hyg_tlt["signal"], ig_spread["signal"]
    )

    st.subheader("Long-Term Conservative Allocation Guidance")
    guide_col1, guide_col2, guide_col3 = st.columns(3)
    with guide_col1:
        st.metric("Suggested Equity Target", equity_target)
    with guide_col2:
        st.metric("Overall Stance", stance)
    with guide_col3:
        st.info(note)

    st.markdown("---")

    # 3. Top-Down Asset Class Rotation Queue (1 to 9)
    st.subheader("3. Asset Class Rotation Queue (Ordered 1–9 Top-Down)")
    basis_choice = st.selectbox(
        "Est. Total Return Basis:",
        ["Annualized Run-Rate", "Period (Lookback)"],
        index=0,
    )
    return_mode = "annualized" if "Annualized" in basis_choice else "period"

    results = []
    for ticker, info in watchlist_universe.items():
        res = evaluate_rotation_asset(
            ticker,
            info,
            daily_prices,
            yields_map,
            macro_statuses,
            vix_risk_off,
            hyg_tlt["signal"],
            ig_spread["signal"],
            clo_vs_ig["signal"],
            xly_xlp["signal"],
            sphb_splv["signal"],
            lookback_days=lookback,
            return_mode=return_mode,
        )
        results.append(res)

    df_results = pd.DataFrame(results)
    if "Priority" in df_results.columns:
        df_results = df_results.sort_values(by="Priority", ascending=True)

    cols = [
        "Priority", "Asset Class", "Ticker", "Name", "30 Day Yield",
        "Est. Total Return", "Signal Gate", "Price", "20 EMA", "50 SMA",
        "200 SMA", "20/50 Crossover", "50/200 Crossover", "Reason",
    ]
    df_results = df_results[[c for c in cols if c in df_results.columns]].reset_index(drop=True)

    def style_signal_gate(val):
        text = str(val)
        if "SAFE TO ROTATE" in text:
            return "background-color: #d4edda; color: #155724; font-weight: bold;"
        if "WAIT" in text:
            return "background-color: #fff3cd; color: #856404; font-weight: bold;"
        return ""

    def style_crossover(val):
        text = str(val)
        if "Bullish Cross" in text:
            return "background-color: #d4edda; color: #155724; font-weight: bold;"
        if "Bearish Cross" in text:
            return "background-color: #f8d7da; color: #721c24; font-weight: bold;"
        return ""

    styled_df = (
        df_results.style.map(style_signal_gate, subset=["Signal Gate"])
        .map(style_crossover, subset=["20/50 Crossover", "50/200 Crossover"])
    )
    st.dataframe(styled_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        st.set_page_config(page_title="Manage Portfolio (MP)", layout="wide")
        st.error("App encountered an error while rendering:")
        st.exception(exc)
