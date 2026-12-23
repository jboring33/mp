"""
trend_health.py — ETF Trend Health & Breadth Scorecard
------------------------------------------------------
Computes a reusable diagnostic for each ETF sleeve using existing yfinance
price series (plus optional High/Low DataFrames for exact Wilder ATR,
optional Volume DataFrame for OBV diagnostics) and config.json metadata
(pa_rule, profile, benchmark, duration_yrs, trend_health).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

DEFAULT_STRETCH_ATR_BY_PROFILE: Dict[str, float] = {
    "Defensive": 2.0,
    "Core": 2.75,
    "High-Beta": 3.25,
    "Commodity": 3.0,
}


@dataclass
class TrendHealthReport:
    ticker: str
    state: str  # "HEALTHY" | "STRETCHED" | "BROKEN" | "UNKNOWN"
    score: float  # 0.0 to 100.0
    sma50_slope_pct: Optional[float]
    sma200_slope_pct: Optional[float]
    ema10w_slope_pct: Optional[float]
    breadth_signal: str
    alignment_signal: str
    atr_ext_50: Optional[float]
    obv_signal: str
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Ticker": self.ticker,
            "Health State": self.state,
            "Health Score": round(self.score, 1),
            "50d Slope (%)": "—" if self.sma50_slope_pct is None else f"{self.sma50_slope_pct:+.2f}%",
            "200d Slope (%)": "—" if self.sma200_slope_pct is None else f"{self.sma200_slope_pct:+.2f}%",
            "10W EMA Slope (%)": "—" if self.ema10w_slope_pct is None else f"{self.ema10w_slope_pct:+.2f}%",
            "Breadth": self.breadth_signal,
            "Credit/Rate": self.alignment_signal,
            "ATR Ext (50d)": "—" if self.atr_ext_50 is None else f"{self.atr_ext_50:+.2f}x",
            "OBV": self.obv_signal,
            "Health Notes": self.notes,
        }


def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def load_universe_from_config(config_path: str = "config.json") -> Dict[str, Dict[str, Any]]:
    cfg = load_config(config_path)
    universe = cfg.get("watchlist_universe", {})
    return universe if isinstance(universe, dict) else {}


def _slope_pct(series: pd.Series, lookback: int = 10) -> Optional[float]:
    s = series.dropna()
    if len(s) <= lookback:
        return None
    prev = float(s.iloc[-lookback - 1])
    curr = float(s.iloc[-1])
    if prev == 0 or np.isnan(prev) or np.isnan(curr):
        return None
    return ((curr - prev) / abs(prev)) * 100.0


def compute_atr(
    ticker: str,
    daily_close: pd.DataFrame,
    daily_high: Optional[pd.DataFrame] = None,
    daily_low: Optional[pd.DataFrame] = None,
    period: int = 14,
) -> Optional[float]:
    """Wilder ATR using High/Low/Close when available, else close-to-close fallback."""
    if daily_close is None or daily_close.empty or ticker not in daily_close.columns:
        return None
    close = daily_close[ticker].dropna()
    if len(close) < period + 1:
        return None

    has_hl = (
        daily_high is not None
        and daily_low is not None
        and not daily_high.empty
        and not daily_low.empty
        and ticker in daily_high.columns
        and ticker in daily_low.columns
    )

    if has_hl:
        df = pd.DataFrame(
            {
                "h": daily_high[ticker],
                "l": daily_low[ticker],
                "c": daily_close[ticker],
            }
        ).dropna()
        if len(df) < period + 1:
            return None
        prev_c = df["c"].shift(1)
        tr = pd.concat(
            [
                df["h"] - df["l"],
                (df["h"] - prev_c).abs(),
                (df["l"] - prev_c).abs(),
            ],
            axis=1,
        ).max(axis=1)
    else:
        tr = close.diff().abs()

    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean().dropna()
    if atr.empty:
        return None
    val = float(atr.iloc[-1])
    return val if val > 0 else None


def evaluate_obv(
    ticker: str,
    daily_close: pd.DataFrame,
    daily_volume: Optional[pd.DataFrame] = None,
    lookback: int = 20,
) -> Dict[str, Any]:
    """
    Informational OBV slope & divergence diagnostic.
    Returns signal in {"RISING", "FALLING", "BULL_DIV", "BEAR_DIV", "FLAT", "N/A"}.
    """
    if (
        daily_close is None
        or daily_volume is None
        or daily_close.empty
        or daily_volume.empty
        or ticker not in daily_close.columns
        or ticker not in daily_volume.columns
    ):
        return {"signal": "N/A", "roc_pct": None, "note": ""}

    pair = pd.DataFrame(
        {
            "c": daily_close[ticker],
            "v": daily_volume[ticker],
        }
    ).dropna()
    if len(pair) < lookback + 10:
        return {"signal": "N/A", "roc_pct": None, "note": ""}

    delta = pair["c"].diff()
    direction = np.where(delta > 0, 1.0, np.where(delta < 0, -1.0, 0.0))
    obv = (direction * pair["v"].astype(float)).cumsum()
    obv_s = pd.Series(obv, index=pair.index)

    ema20 = obv_s.ewm(span=20, adjust=False).mean()
    prev_obv = float(obv_s.iloc[-lookback - 1])
    curr_obv = float(obv_s.iloc[-1])
    curr_ema = float(ema20.iloc[-1])

    prev_c = float(pair["c"].iloc[-lookback - 1])
    curr_c = float(pair["c"].iloc[-1])
    if prev_c == 0:
        return {"signal": "N/A", "roc_pct": None, "note": ""}
    price_chg_pct = ((curr_c - prev_c) / abs(prev_c)) * 100.0

    denom = abs(prev_obv)
    obv_roc_pct = ((curr_obv - prev_obv) / denom) * 100.0 if denom > 0 else 0.0
    above_ema = curr_obv >= curr_ema

    if price_chg_pct > 1.0 and obv_roc_pct < -3.0 and not above_ema:
        return {
            "signal": "BEAR_DIV",
            "roc_pct": round(obv_roc_pct, 1),
            "note": f"OBV bear div ({obv_roc_pct:+.1f}%)",
        }
    if price_chg_pct < -1.0 and obv_roc_pct > 3.0 and above_ema:
        return {
            "signal": "BULL_DIV",
            "roc_pct": round(obv_roc_pct, 1),
            "note": f"OBV bull div ({obv_roc_pct:+.1f}%)",
        }
    if above_ema and obv_roc_pct >= 0:
        return {
            "signal": "RISING",
            "roc_pct": round(obv_roc_pct, 1),
            "note": f"OBV rising ({obv_roc_pct:+.1f}%)",
        }
    if (not above_ema) and obv_roc_pct < 0:
        return {
            "signal": "FALLING",
            "roc_pct": round(obv_roc_pct, 1),
            "note": f"OBV falling ({obv_roc_pct:+.1f}%)",
        }
    return {
        "signal": "FLAT",
        "roc_pct": round(obv_roc_pct, 1),
        "note": f"OBV flat ({obv_roc_pct:+.1f}%)",
    }


def evaluate_breadth_rsp_spy(daily_close: pd.DataFrame, lookback: int = 20) -> Dict[str, Any]:
    """Measures equal-weight vs. cap-weight participation via RSP / SPY."""
    if (
        daily_close is None
        or daily_close.empty
        or "RSP" not in daily_close.columns
        or "SPY" not in daily_close.columns
    ):
        return {"signal": "N/A", "roc_pct": 0.0, "healthy": True}

    pair = daily_close[["RSP", "SPY"]].dropna()
    if len(pair) < lookback + 10:
        return {"signal": "N/A", "roc_pct": 0.0, "healthy": True}

    ratio = pair["RSP"] / pair["SPY"]
    ema20 = ratio.ewm(span=20, adjust=False).mean()
    curr = float(ratio.iloc[-1])
    prev = float(ratio.iloc[-lookback - 1])
    roc = ((curr - prev) / prev) * 100.0 if prev else 0.0
    above_ema = curr >= float(ema20.iloc[-1])

    if above_ema and roc >= 0:
        return {"signal": "BROAD", "roc_pct": round(roc, 2), "healthy": True}
    if roc < -1.5 and not above_ema:
        return {"signal": "NARROW", "roc_pct": round(roc, 2), "healthy": False}
    return {"signal": "MIXED", "roc_pct": round(roc, 2), "healthy": True}


def _classify_sleeve(meta: Dict[str, Any]) -> str:
    pa_rule = str(meta.get("pa_rule", "")).upper()
    profile = str(meta.get("profile", "")).lower()
    benchmark = str(meta.get("benchmark", "")).upper()
    duration = float(meta.get("duration_yrs", 0.0) or 0.0)

    if pa_rule == "CASH_STABLE":
        return "cash"
    if profile == "commodity":
        return "commodity"
    if benchmark in {"SPY", "QQQ"}:
        return "equity"
    if duration > 1.0 or "CREDIT" in str(meta.get("asset_class", "")).upper():
        return "bond"
    return "other"


def _resolve_stretch_threshold(
    meta: Dict[str, Any],
    health_cfg: Dict[str, Any],
    fallback_threshold: float,
) -> float:
    profile = str(meta.get("profile", ""))
    by_profile = health_cfg.get("stretch_atr_by_profile", {})
    if isinstance(by_profile, dict) and profile in by_profile:
        return float(by_profile[profile])
    if profile in DEFAULT_STRETCH_ATR_BY_PROFILE:
        return DEFAULT_STRETCH_ATR_BY_PROFILE[profile]
    if "stretch_atr_multiplier" in health_cfg:
        return float(health_cfg["stretch_atr_multiplier"])
    return float(fallback_threshold)


def _alignment_check(
    ticker: str,
    sleeve_type: str,
    duration_yrs: float,
    rate_regime: str,
    hyg_tlt_signal: str,
    ig_spread_signal: str,
    vix_risk_off: bool,
) -> tuple[str, float, list[str]]:
    t = ticker.upper()
    notes: list[str] = []
    adj = 0.0

    credit_ok = ("BULLISH" in str(hyg_tlt_signal)) and ("BULLISH" in str(ig_spread_signal))
    hiking = "HIKING" in str(rate_regime)
    falling = "FALLING" in str(rate_regime)

    if sleeve_type == "cash":
        if hiking:
            adj += 5.0
            notes.append("hiking rates support carry")
        return ("CARRY OK", adj, notes)

    if sleeve_type == "bond":
        if credit_ok:
            adj += 5.0
            notes.append("credit spreads confirming")
        else:
            adj -= 10.0
            notes.append("credit spread divergence")
        if t == "LQD" and hiking:
            adj -= 10.0
            notes.append("rate hiking headwind")
        elif duration_yrs >= 3.0 and falling:
            adj += 5.0
            notes.append("falling rates tailwind")
        sig = "ALIGNED" if adj >= 0 else "HEADWIND"
        return (sig, adj, notes)

    if vix_risk_off:
        adj -= 15.0
        notes.append("VIX risk-off active")
    if not credit_ok:
        adj -= 10.0
        notes.append("credit not confirming")
    else:
        adj += 5.0
    if sleeve_type == "equity" and hiking:
        adj -= 5.0
        notes.append("hiking rate pressure")

    sig = "ALIGNED" if adj >= 0 else "DIVERGENT"
    return (sig, adj, notes)


def evaluate_trend_health(
    ticker: str,
    daily_close: pd.DataFrame,
    weekly_close: Optional[pd.DataFrame] = None,
    *,
    meta: Optional[Dict[str, Any]] = None,
    health_cfg: Optional[Dict[str, Any]] = None,
    rate_regime: str = "NEUTRAL",
    hyg_tlt_signal: str = "BULLISH",
    ig_spread_signal: str = "BULLISH",
    vix_risk_off: bool = False,
    daily_high: Optional[pd.DataFrame] = None,
    daily_low: Optional[pd.DataFrame] = None,
    daily_volume: Optional[pd.DataFrame] = None,
    stretch_atr_threshold: float = 3.0,
) -> TrendHealthReport:
    """Evaluates a single ETF using config.json metadata and market internals."""
    t = str(ticker).upper()
    meta = meta or {}
    health_cfg = health_cfg or {}

    if daily_close is None or daily_close.empty or t not in daily_close.columns:
        return TrendHealthReport(
            ticker=t,
            state="UNKNOWN",
            score=0.0,
            sma50_slope_pct=None,
            sma200_slope_pct=None,
            ema10w_slope_pct=None,
            breadth_signal="N/A",
            alignment_signal="N/A",
            atr_ext_50=None,
            obv_signal="N/A",
            notes="Missing price history",
        )

    close = daily_close[t].dropna()
    if len(close) < 20:
        return TrendHealthReport(
            ticker=t,
            state="UNKNOWN",
            score=0.0,
            sma50_slope_pct=None,
            sma200_slope_pct=None,
            ema10w_slope_pct=None,
            breadth_signal="N/A",
            alignment_signal="N/A",
            atr_ext_50=None,
            obv_signal="N/A",
            notes="Insufficient bars",
        )

    curr_p = float(close.iloc[-1])
    sleeve_type = _classify_sleeve(meta)
    duration_yrs = float(meta.get("duration_yrs", 0.0) or 0.0)
    stretch_thresh = _resolve_stretch_threshold(meta, health_cfg, stretch_atr_threshold)
    breadth_lookback = int(health_cfg.get("breadth_lookback_days", 20) or 20)

    sma50_s = close.rolling(50).mean()
    sma200_s = close.rolling(200).mean()
    sma50_slope = _slope_pct(sma50_s, lookback=10) if len(close) >= 60 else None
    sma200_slope = _slope_pct(sma200_s, lookback=20) if len(close) >= 220 else None

    ema10w_slope: Optional[float] = None
    weekly_ok = True
    if weekly_close is not None and not weekly_close.empty and t in weekly_close.columns:
        w = weekly_close[t].dropna()
        if len(w) >= 14:
            ema10w = w.ewm(span=10, adjust=False).mean()
            ema10w_slope = _slope_pct(ema10w, lookback=3)
            weekly_ok = float(w.iloc[-1]) >= float(ema10w.iloc[-1])

    atr = compute_atr(t, daily_close, daily_high, daily_low, period=14)
    atr_ext_50: Optional[float] = None
    if atr and len(close) >= 50:
        sma50_val = float(sma50_s.iloc[-1])
        if not np.isnan(sma50_val):
            atr_ext_50 = (curr_p - sma50_val) / atr

    obv_info = evaluate_obv(t, daily_close, daily_volume, lookback=breadth_lookback)
    breadth = evaluate_breadth_rsp_spy(daily_close, lookback=breadth_lookback)
    align_sig, align_adj, notes = _alignment_check(
        t,
        sleeve_type,
        duration_yrs,
        rate_regime,
        hyg_tlt_signal,
        ig_spread_signal,
        vix_risk_off,
    )

    if sleeve_type == "cash":
        nav_63_ok = True
        if len(close) >= 63:
            p63 = float(close.iloc[-63])
            nav_63_ok = p63 <= 0 or ((curr_p - p63) / p63) * 100.0 >= -1.0
        score = float(np.clip((80.0 if nav_63_ok else 35.0) + align_adj, 0.0, 100.0))
        state = "HEALTHY" if nav_63_ok else "BROKEN"
        if not nav_63_ok:
            notes.append("3M NAV drawdown > 1%")
        return TrendHealthReport(
            ticker=t,
            state=state,
            score=score,
            sma50_slope_pct=sma50_slope,
            sma200_slope_pct=sma200_slope,
            ema10w_slope_pct=ema10w_slope,
            breadth_signal="CASH",
            alignment_signal=align_sig,
            atr_ext_50=atr_ext_50,
            obv_signal="—",
            notes="; ".join(notes) if notes else "NAV stable",
        )

    score = 50.0
    if len(close) >= 50 and curr_p >= float(sma50_s.iloc[-1]):
        score += 10.0
    else:
        score -= 12.0
        notes.append("below 50-SMA")

    if len(close) >= 200 and curr_p >= float(sma200_s.iloc[-1]):
        score += 15.0
    elif len(close) >= 200:
        score -= 20.0
        notes.append("below 200-SMA")

    if sma50_slope is not None:
        score += 8.0 if sma50_slope > 0 else -8.0
        if sma50_slope <= 0:
            notes.append("50-SMA flat/falling")

    if sma200_slope is not None:
        score += 7.0 if sma200_slope > 0 else -10.0

    if ema10w_slope is not None:
        score += 5.0 if (weekly_ok and ema10w_slope > 0) else -5.0

    is_equity = sleeve_type == "equity"
    if is_equity:
        if breadth["healthy"]:
            score += 5.0 if breadth["signal"] == "BROAD" else 0.0
        else:
            score -= 10.0
            notes.append(f"RSP/SPY {breadth['roc_pct']:+.2f}%")

    score = float(np.clip(score + align_adj, 0.0, 100.0))

    broken = (
        (len(close) >= 200 and curr_p < float(sma200_s.iloc[-1]) and (sma200_slope or 0) < 0)
        or (not weekly_ok and (len(close) >= 50 and curr_p < float(sma50_s.iloc[-1])))
        or score < 40.0
    )
    stretched = (
        not broken
        and (
            (atr_ext_50 is not None and atr_ext_50 >= stretch_thresh)
            or (is_equity and not breadth["healthy"] and score >= 55.0)
        )
    )

    if broken:
        state = "BROKEN"
    elif stretched:
        state = "STRETCHED"
        if atr_ext_50 is not None and atr_ext_50 >= stretch_thresh:
            notes.append(f"extended {atr_ext_50:.1f}x ATR (>= {stretch_thresh:.2f}x)")
    else:
        state = "HEALTHY"

    if obv_info["note"] and sleeve_type in {"equity", "commodity"}:
        notes.append(obv_info["note"])

    return TrendHealthReport(
        ticker=t,
        state=state,
        score=score,
        sma50_slope_pct=sma50_slope,
        sma200_slope_pct=sma200_slope,
        ema10w_slope_pct=ema10w_slope,
        breadth_signal=breadth["signal"] if is_equity else "—",
        alignment_signal=align_sig,
        atr_ext_50=atr_ext_50,
        obv_signal=obv_info["signal"] if sleeve_type in {"equity", "commodity"} else "—",
        notes="; ".join(notes) if notes else "Trend & internals aligned",
    )


def build_trend_health_df(
    universe: Dict[str, Dict[str, Any]],
    daily_close: pd.DataFrame,
    weekly_close: Optional[pd.DataFrame] = None,
    *,
    health_cfg: Optional[Dict[str, Any]] = None,
    rate_regime: str = "NEUTRAL",
    hyg_tlt_signal: str = "BULLISH",
    ig_spread_signal: str = "BULLISH",
    vix_risk_off: bool = False,
    daily_high: Optional[pd.DataFrame] = None,
    daily_low: Optional[pd.DataFrame] = None,
    daily_volume: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Builds a scorecard DataFrame across all tickers in watchlist_universe."""
    rows = []
    for ticker, meta in universe.items():
        report = evaluate_trend_health(
            ticker=ticker,
            daily_close=daily_close,
            weekly_close=weekly_close,
            meta=meta if isinstance(meta, dict) else {},
            health_cfg=health_cfg,
            rate_regime=rate_regime,
            hyg_tlt_signal=hyg_tlt_signal,
            ig_spread_signal=ig_spread_signal,
            vix_risk_off=vix_risk_off,
            daily_high=daily_high,
            daily_low=daily_low,
            daily_volume=daily_volume,
        )
        rows.append(report.to_dict())
    return pd.DataFrame(rows)
