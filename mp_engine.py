"""
mp_engine.py — Core calculation & 10-tier rotation engine for MP.py / app.py
"""

import json
import os
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

CONFIG_FILE = "config.json"
SEC_YIELDS_OVERRIDE_FILE = "sec_yields_override.json"
CASH_TICKERS = {"SGOV", "JPST", "JAAA"}

DEFAULT_PA_RULES = {
    "SGOV": "CASH_STABLE",
    "JPST": "CASH_STABLE",
    "JAAA": "CASH_STABLE",
    "LQD": "SMA50_TREND",
    "IEI": "SMA50_TREND",
    "TIP": "SMA50_TREND",
    "IAU": "SMA200_TREND",
    "SCHD": "SMA200_TREND",
    "VTV": "SMA200_TREND",
    "VUG": "SMA200_TREND",
}

DEFAULT_DURATIONS = {
    "SGOV": 0.11,
    "JPST": 0.57,
    "JAAA": 0.22,
    "LQD": 7.55,
    "IEI": 4.23,
    "TIP": 6.22,
    "IAU": 0.0,
    "SCHD": 0.0,
    "VTV": 0.0,
    "VUG": 0.0,
}

ROTATION_MATRIX_SPECS = {
    "SGOV": (
        "CASH_STABLE",
        "ANY",
        "Hiking rates or risk-off; zero-credit-risk dry powder anchor",
        "Rate cuts + risk-on where higher-score sleeves clear",
    ),
    "JPST": (
        "CASH_STABLE",
        "ANY",
        "Diversified ultra-short IG carry between SGOV and JAAA",
        "3M NAV drop > 1%, or higher-scoring JAAA / non-cash tiers clear for DCA",
    ),
    "JAAA": (
        "CASH_STABLE",
        "ANY",
        "Floating-rate carry; JAAA/LQD bullish or hiking Fed",
        "3M NAV drop > 1% or severe credit-freeze spread shock",
    ),
    "LQD": (
        "SMA50_TREND",
        "CREDIT_OK",
        "Price > 50 SMA, LQD/IEF & HYG/TLT bullish, rates not hiking",
        "Fed hiking + duration drag, VIX spike, or spreads widen",
    ),
    "IEI": (
        "SMA50_TREND",
        "ANY",
        "Price > 50 SMA and falling/peaking rates",
        "Yield breakout above 50-SMA eroding NAV",
    ),
    "TIP": (
        "SMA50_TREND",
        "ANY",
        "Price > 50 SMA with sticky/rising CPI expectations",
        "Real yields surging + price breaks below 50 SMA",
    ),
    "IAU": (
        "SMA200_TREND",
        "ANY",
        "Price > 200 SMA; monetary/debasement hedge active",
        "Holds below 200 SMA or score drops below threshold",
    ),
    "SCHD": (
        "SMA200_TREND",
        "EQUITY_CAUTIOUS",
        "Price > 200 SMA, VIX safe, <= 1 weekly RISK-OFF gauge",
        "2+ weekly gauges RISK-OFF, VIX breach, or 200 SMA loss",
    ),
    "VTV": (
        "SMA200_TREND",
        "EQUITY_CAUTIOUS",
        "Same as SCHD, ideally backed by RSP/SPY breadth",
        "Broad macro/VIX defensive flip or 200 SMA breakdown",
    ),
    "VUG": (
        "SMA200_TREND",
        "EQUITY_RISK_ON",
        "QQQ RISK-ON, credit bullish, XLY/XLP or SPHB/SPLV bullish, > 200 SMA",
        "Any RISK-OFF gauge, credit/appetite split, or 200 SMA loss",
    ),
}

DEFAULT_CONFIG = {
    "whipsaw_params": {"vix_warning_level": 22.0, "momentum_lookback_days": 63},
    "asset_profiles": {
        "Defensive": {"max_dist_50sma_pct": 5.0, "rvol_threshold": 0.9},
        "Core": {"max_dist_50sma_pct": 7.0, "rvol_threshold": 1.1},
        "High-Beta": {"max_dist_50sma_pct": 12.0, "rvol_threshold": 1.3},
        "Commodity": {"max_dist_50sma_pct": 10.0, "rvol_threshold": 1.0},
    },
    "watchlist_universe": {},
}


def load_config():
    cfg = {
        "whipsaw_params": dict(DEFAULT_CONFIG["whipsaw_params"]),
        "asset_profiles": {k: dict(v) for k, v in DEFAULT_CONFIG["asset_profiles"].items()},
        "watchlist_universe": {},
    }
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                cfg["whipsaw_params"].update(raw.get("whipsaw_params", {}))
                for k, v in raw.get("asset_profiles", {}).items():
                    cfg["asset_profiles"][k] = {**cfg["asset_profiles"].get(k, {}), **v}
                for ticker, meta in raw.get("watchlist_universe", {}).items():
                    merged_meta = dict(meta)
                    merged_meta.setdefault("pa_rule", DEFAULT_PA_RULES.get(ticker, "SMA200_TREND"))
                    merged_meta.setdefault("duration_yrs", DEFAULT_DURATIONS.get(ticker, 0.0))
                    cfg["watchlist_universe"][ticker] = merged_meta
        except Exception:
            pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=4)
    except Exception:
        pass


def _load_yield_overrides():
    if not os.path.exists(SEC_YIELDS_OVERRIDE_FILE):
        return {}
    try:
        with open(SEC_YIELDS_OVERRIDE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return {}
        data = raw.get("yields", raw) if isinstance(raw.get("yields"), dict) else raw
        out = {}
        for k, v in data.items():
            if isinstance(v, dict):
                v = v.get("yield_30d") or v.get("yield") or v.get("value")
            if v is None or v == "":
                continue
            if isinstance(v, (int, float)):
                pct = float(v) * 100.0 if 0 < abs(float(v)) <= 0.35 else float(v)
                out[str(k).upper()] = f"{pct:.2f}%"
            else:
                s = str(v).strip()
                out[str(k).upper()] = s if s.endswith("%") else f"{s}%"
        return out
    except Exception:
        return {}


def _extract_field(df, field_name, tickers):
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        lvl0, lvl1 = df.columns.get_level_values(0), df.columns.get_level_values(1)
        if field_name in lvl0:
            out = df[field_name]
        elif field_name in lvl1:
            out = df.xs(field_name, axis=1, level=1)
        else:
            return pd.DataFrame()
    else:
        out = df[[field_name]] if field_name in df.columns else df
        if field_name in df.columns and len(tickers) == 1:
            out.columns = tickers
    if isinstance(out, pd.Series):
        out = out.to_frame()
    return out.dropna(how="all")


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_data(tickers):
    extras = [
        "SPY", "QQQ", "DIA", "^VIX", "RSP", "XLY", "XLP",
        "SPHB", "SPLV", "IWM", "IAU", "TLT", "HYG", "IEF", "^IRX", "^TNX",
    ]
    all_tickers = sorted(set(list(tickers) + extras))
    d_data = yf.download(all_tickers, period="2y", interval="1d", auto_adjust=True, progress=False)
    w_data = yf.download(all_tickers, period="2y", interval="1wk", auto_adjust=True, progress=False)
    return (
        _extract_field(d_data, "Close", all_tickers),
        _extract_field(d_data, "Volume", all_tickers),
        _extract_field(w_data, "Close", all_tickers),
    )


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_30d_yields(tickers):
    """Yield lookup using sec_yields_override.json when present, else yfinance."""
    overrides = _load_yield_overrides()
    out = {}
    for t in tickers:
        key = str(t).upper()
        if key in overrides:
            out[t] = overrides[key]
            continue
        formatted = "—"
        try:
            info = yf.Ticker(t).info or {}
            raw = (
                info.get("yield")
                or info.get("trailingAnnualDividendYield")
                or info.get("dividendYield")
            )
            if raw is not None and float(raw) > 0:
                val = float(raw)
                pct = val * 100.0 if val <= 0.35 else val
                formatted = f"{pct:.2f}%"
        except Exception:
            formatted = "—"
        out[t] = formatted
    return out


def parse_yield_pct(yield_str):
    if not yield_str or yield_str == "—":
        return 0.0
    try:
        return float(str(yield_str).replace("%", "").strip())
    except ValueError:
        return 0.0


def compute_est_total_return(p_series, yield_str, lookback_days=63, mode="annualized", ticker=None):
    if p_series is None or len(p_series) <= lookback_days:
        return "—", None
    start_p, end_p = float(p_series.iloc[-lookback_days - 1]), float(p_series.iloc[-1])
    if start_p <= 0:
        return "—", None
    ann_yield = parse_yield_pct(yield_str)
    if ticker in CASH_TICKERS:
        est = ann_yield if mode == "annualized" else ann_yield * (lookback_days / 252.0)
        return f"{est:+.2f}%", est
    price_ret = ((end_p - start_p) / start_p) * 100.0
    if mode == "annualized":
        est = ann_yield + price_ret * (252.0 / lookback_days)
    else:
        est = ann_yield * (lookback_days / 252.0) + price_ret
    return f"{est:+.2f}%", est


def evaluate_fed_rate_regime(daily_prices):
    irx = daily_prices["^IRX"].dropna() if "^IRX" in daily_prices.columns else pd.Series(dtype=float)
    tnx = daily_prices["^TNX"].dropna() if "^TNX" in daily_prices.columns else pd.Series(dtype=float)
    if len(irx) < 50 or len(tnx) < 50:
        return "NEUTRAL 🟡", 0.0, 0.0, "Insufficient yield history"
    irx_now, irx_50 = float(irx.iloc[-1]), float(irx.rolling(50).mean().iloc[-1])
    tnx_now, tnx_50 = float(tnx.iloc[-1]), float(tnx.rolling(50).mean().iloc[-1])
    if irx_now > irx_50 and tnx_now > tnx_50:
        return "HIKING 🔴", irx_now, tnx_now, "Rates > 50-SMA: gate long duration (LQD); favor SGOV/JPST/JAAA"
    if irx_now < irx_50 and tnx_now < tnx_50:
        return "FALLING 🟢", irx_now, tnx_now, "Rates < 50-SMA: duration tailwind supports LQD, IEI, TIP"
    return "MIXED 🟡", irx_now, tnx_now, "Rates diverging: rely on credit spreads and MA trend"


def evaluate_macro_gauge_weekly(weekly_prices, bench, vix_level, vix_thresh):
    if weekly_prices.empty or bench not in weekly_prices.columns:
        return "RISK-OFF 🔴", 0.0, 0.0
    s = weekly_prices[bench].dropna()
    if len(s) < 13:
        return "RISK-OFF 🔴", 0.0, 0.0

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    ema10_s = s.ewm(span=10, adjust=False).mean()
    ema10 = float(ema10_s.iloc[-1])
    prev_ema10 = float(ema10_s.iloc[-2])
    prev2_ema10 = float(ema10_s.iloc[-3])
    dist = abs(curr - ema10) / ema10 * 100.0 if ema10 else 0.0

    if vix_level >= vix_thresh or curr < ema10:
        status = "RISK-OFF 🔴"
    elif curr >= ema10 and ema10 > prev_ema10 and dist > 0.8:
        was_already_on = (prev >= prev_ema10) and (prev_ema10 > prev2_ema10)
        status = "RISK-ON 🟢" if was_already_on else "CONFIRM 🟡"
    else:
        status = "CAUTION 🟡"

    return status, curr, ema10


def evaluate_ratio_pair(daily_prices, num, den, lookback=20):
    if daily_prices.empty or num not in daily_prices.columns or den not in daily_prices.columns:
        return {"ratio": 0.0, "roc_20": 0.0, "signal": "BEARISH 🔴"}
    pair = daily_prices[[num, den]].dropna()
    if len(pair) < lookback + 5:
        return {"ratio": 0.0, "roc_20": 0.0, "signal": "BEARISH 🔴"}
    ratio = pair[num] / pair[den]
    curr, prev = float(ratio.iloc[-1]), float(ratio.iloc[-lookback])
    roc = ((curr - prev) / prev) * 100.0 if prev else 0.0
    ema20 = float(ratio.ewm(span=20, adjust=False).mean().iloc[-1])
    return {
        "ratio": round(curr, 4),
        "roc_20": round(roc, 2),
        "signal": "BULLISH 🟢" if curr >= ema20 else "BEARISH 🔴",
    }


def _detect_crossover(fast, slow, win=10):
    diff = (fast - slow).dropna()
    if len(diff) < 2:
        return "No Cross"
    recent = diff.tail(win + 1).values
    bull = any(recent[i - 1] <= 0 and recent[i] > 0 for i in range(1, len(recent)))
    bear = any(recent[i - 1] >= 0 and recent[i] < 0 for i in range(1, len(recent)))
    if diff.iloc[-2] <= 0 and diff.iloc[-1] > 0:
        return "Bullish Cross Today"
    if diff.iloc[-2] >= 0 and diff.iloc[-1] < 0:
        return "Bearish Cross Today"
    if bull and diff.iloc[-1] > 0:
        return f"Bullish Cross ({win}d)"
    if bear and diff.iloc[-1] < 0:
        return f"Bearish Cross ({win}d)"
    return "No Cross"


def compute_mas_and_crossovers(p_series, win=10):
    ema20 = f"${float(p_series.ewm(span=20, adjust=False).mean().iloc[-1]):.2f}"
    if len(p_series) < 50:
        return ema20, "—", "—", "Insufficient (<50d)", "Insufficient (<50d)"
    sma50_s = p_series.rolling(50).mean()
    c20_50 = _detect_crossover(p_series.rolling(20).mean(), sma50_s, win)
    sma50 = f"${float(sma50_s.iloc[-1]):.2f}"
    if len(p_series) < 200:
        return ema20, sma50, "—", c20_50, "Insufficient (<200d)"
    sma200_s = p_series.rolling(200).mean()
    c50_200 = _detect_crossover(sma50_s, sma200_s, win)
    return ema20, sma50, f"${float(sma200_s.iloc[-1]):.2f}", c20_50, c50_200


def evaluate_rotation_asset(
    ticker, info, daily_prices, yields_map, macro_statuses, vix_risk_off,
    rate_regime, hyg_tlt, ig_spread, clo_vs_ig, xly_xlp, sphb_splv,
    lookback_days=63, return_mode="annualized",
):
    priority = int(info.get("priority", 99))
    asset_class = str(info.get("asset_class", ticker))
    name = info.get("name", ticker)
    yield_str = yields_map.get(ticker, "—")

    if daily_prices.empty or ticker not in daily_prices.columns or daily_prices[ticker].dropna().empty:
        return {
            "Priority": priority, "Asset Class": asset_class, "Ticker": ticker, "Name": name,
            "30 Day Yield": yield_str, "Est. Total Return": "—", "Score": 0.0,
            "Action": "HOLD 🟡", "Signal Gate": "N/A", "Price": "—", "20 EMA": "—",
            "50 SMA": "—", "200 SMA": "—", "20/50 Crossover": "N/A", "50/200 Crossover": "N/A",
            "Reason": "Data unavailable",
        }

    p = daily_prices[ticker].dropna()
    curr_p = float(p.iloc[-1])
    ema20, sma50, sma200, c20_50, c50_200 = compute_mas_and_crossovers(p)
    est_str, est_pct = compute_est_total_return(
        p, yield_str, lookback_days, return_mode, ticker=ticker
    )

    rule = info.get("pa_rule", DEFAULT_PA_RULES.get(ticker, "SMA200_TREND"))
    gate = info.get("min_regime", "ANY")
    duration = float(info.get("duration_yrs", DEFAULT_DURATIONS.get(ticker, 0.0)))
    yield_pct = parse_yield_pct(yield_str)
    ret_val = est_pct if est_pct is not None else yield_pct

    trend_ok, trend_note = True, "Trend OK"
    if rule == "CASH_STABLE" and len(p) >= 63:
        p63 = float(p.iloc[-63])
        if p63 > 0 and ((curr_p - p63) / p63) * 100.0 < -1.0:
            trend_ok, trend_note = False, "3M NAV drop > 1%"
    elif rule == "SMA50_TREND" and len(p) >= 50:
        sma50_v = float(p.rolling(50).mean().iloc[-1])
        trend_ok = curr_p >= sma50_v
        trend_note = "Above 50 SMA" if trend_ok else "Below 50 SMA"
    elif rule == "SMA200_TREND" and len(p) >= 200:
        sma200_v = float(p.rolling(200).mean().iloc[-1])
        trend_ok = curr_p >= sma200_v
        trend_note = "Above 200 SMA" if trend_ok else "Below 200 SMA"

    credit_ok = ("BULLISH" in hyg_tlt) and ("BULLISH" in ig_spread)
    risk_app_ok = ("BULLISH" in xly_xlp) or ("BULLISH" in sphb_splv)
    risk_off_cnt = sum(1 for s in macro_statuses.values() if "RISK-OFF" in s)
    hiking, falling = "HIKING" in rate_regime, "FALLING" in rate_regime

    score = ret_val + (yield_pct * 0.25) + (2.0 if trend_ok else -4.0)
    if ticker == "JAAA" and "BULLISH" in clo_vs_ig:
        score += 1.0
    if ticker in ("IEI", "TIP") and falling:
        score += 1.5
    if ticker in CASH_TICKERS and hiking:
        score += 1.5

    veto = None
    if gate == "CREDIT_OK":
        if vix_risk_off or not credit_ok:
            veto = "Credit/VIX gate failed"
        elif hiking and duration >= 5.0:
            veto = "Fed hiking + duration drag"
    elif gate == "EQUITY_CAUTIOUS" and (vix_risk_off or risk_off_cnt >= 2):
        veto = "Macro/VIX defensive"
    elif gate == "EQUITY_RISK_ON":
        bench = info.get("benchmark", "QQQ")
        if vix_risk_off or risk_off_cnt >= 1 or "RISK-ON" not in macro_statuses.get(bench, ""):
            veto = f"{bench}/macro not risk-on"
        elif not (credit_ok and risk_app_ok):
            veto = "Credit/appetite unconfirmed"

    if veto or not trend_ok:
        gate_badge = "WAIT / GATED"
        action = "ROTATE OUT 🔴" if (not trend_ok and ticker in ("LQD", "IEI", "TIP", "IAU")) else "HOLD 🟡"
        reason = f"{trend_note}; {veto}" if veto else trend_note
    else:
        gate_badge = "SAFE TO ROTATE"
        action = "ROTATE IN 🟢" if score >= 5.5 else "HOLD 🟡"
        reason = f"{trend_note}; gates cleared"

    return {
        "Priority": priority, "Asset Class": asset_class, "Ticker": ticker, "Name": name,
        "30 Day Yield": yield_str, "Est. Total Return": est_str, "Score": round(score, 2),
        "Action": action, "Signal Gate": gate_badge, "Price": f"${curr_p:.2f}",
        "20 EMA": ema20, "50 SMA": sma50, "200 SMA": sma200,
        "20/50 Crossover": c20_50, "50/200 Crossover": c50_200, "Reason": reason,
    }


def compute_rotation_direction(df_results, macro_statuses, vix_risk_off, rate_regime, ig_spread_signal):
    risk_off_cnt = sum(1 for s in macro_statuses.values() if "RISK-OFF" in s)
    credit_bearish = "BEARISH" in ig_spread_signal
    hiking = "HIKING" in rate_regime

    eligible = df_results[df_results["Signal Gate"] == "SAFE TO ROTATE"]
    if eligible.empty:
        return "SHIFT DEFENSIVE → SGOV / JPST / JAAA", "No non-cash sleeves cleared all gates; protect NAV."

    top = eligible.sort_values(["Score", "Priority"], ascending=[False, True]).iloc[0]
    prio, ticker = int(top["Priority"]), top["Ticker"]

    if vix_risk_off or risk_off_cnt >= 2:
        return f"SHIFT DEFENSIVE → {ticker} (Tier {prio})", "Macro/VIX risk-off overrides lower-tier chase."
    if prio >= 8 and not credit_bearish:
        return f"SHIFT UP-TIER EQUITY → {ticker} (Tier {prio})", "Weekly macro, credit, and 200-SMA trends support equities."
    if prio == 7:
        return "TILT HEDGE → IAU (Tier 7)", "Metals cleared 200-SMA while equities/credit remain gated."
    if hiking and prio in (4, 5, 6):
        return "STAY SHORT / FLOATING → JAAA / JPST / SGOV", "Fed hiking favors short/floating carry over duration."
    return f"HOLD / ROTATE TO {ticker} (Tier {prio})", "Highest-scoring sleeve within current regime caps."


def build_matrix_df(df_results):
    rows = []
    for _, r in df_results.sort_values("Priority").iterrows():
        t = r["Ticker"]
        pa_gate, reg_gate, rot_in, rot_out = ROTATION_MATRIX_SPECS.get(
            t, ("SMA200_TREND", "ANY", "Trend confirmed", "Trend broken")
        )
        rows.append({
            "Priority": r["Priority"],
            "Ticker": t,
            "Asset Class": r["Asset Class"],
            "Price-Action Gate": pa_gate,
            "Regime / Flow Gate": reg_gate,
            "Rotate In When": rot_in,
            "Rotate Out / Gate When": rot_out,
            "Action": r["Action"],
        })
    return pd.DataFrame(rows)


def compute_regime_caps(macro_statuses, vix_risk_off, rate_regime, ig_spread_signal):
    risk_off_cnt = sum(1 for s in macro_statuses.values() if "RISK-OFF" in s)
    caution_cnt = sum(1 for s in macro_statuses.values() if "CAUTION" in s)
    credit_bearish = "BEARISH" in ig_spread_signal
    eq_cap = (
        0.35 if (vix_risk_off or risk_off_cnt >= 2)
        else (0.55 if (risk_off_cnt == 1 or caution_cnt >= 2 or credit_bearish) else 0.75)
    )
    lqd_cap = 0.0 if credit_bearish else (0.15 if "HIKING" in rate_regime else 0.35)
    return eq_cap, lqd_cap


def scores_to_target_weights(
    df_results,
    macro_statuses,
    vix_risk_off,
    rate_regime,
    ig_spread_signal,
):
    """Converts rotation scores & regime caps into normalized target weights."""
    if df_results is None or df_results.empty or "Ticker" not in df_results.columns:
        return {t: 1.0 / len(CASH_TICKERS) for t in CASH_TICKERS}

    tickers = [str(t) for t in df_results["Ticker"]]
    weights = {t: 0.0 for t in tickers}

    eq_cap, lqd_cap = compute_regime_caps(
        macro_statuses, vix_risk_off, rate_regime, ig_spread_signal
    )

    raw = {}
    for _, row in df_results.iterrows():
        t = str(row["Ticker"])
        action = str(row.get("Action", ""))
        gate = str(row.get("Signal Gate", ""))
        if "ROTATE OUT" in action:
            raw[t] = 0.0
            continue

        score = float(row.get("Score", 0.0) or 0.0)
        if gate == "SAFE TO ROTATE":
            raw[t] = max(score, 0.5)
        elif t in CASH_TICKERS:
            raw[t] = max(score, 0.1) * 0.25
        else:
            raw[t] = 0.0

    equity_tickers = [
        str(r["Ticker"])
        for _, r in df_results.iterrows()
        if "EQUITY" in str(r.get("Asset Class", "")).upper()
        or str(r["Ticker"]) in {"SCHD", "VTV", "VUG"}
    ]
    eq_sum = sum(raw.get(t, 0.0) for t in equity_tickers)
    total_raw = sum(raw.values())
    if total_raw > 0 and eq_sum > 0:
        eq_share = eq_sum / total_raw
        if eq_share > eq_cap and eq_cap > 0:
            scale = (eq_cap * (total_raw - eq_sum)) / (eq_sum * max(1.0 - eq_cap, 1e-6))
            for t in equity_tickers:
                raw[t] *= scale

    if "LQD" in raw and lqd_cap == 0.0:
        raw["LQD"] = 0.0

    total = sum(raw.values())
    if total <= 0:
        cash_elig = [t for t in tickers if t in CASH_TICKERS] or tickers
        even = 1.0 / len(cash_elig)
        for t in cash_elig:
            weights[t] = even
        return weights

    for t in tickers:
        weights[t] = raw.get(t, 0.0) / total
    return weights
