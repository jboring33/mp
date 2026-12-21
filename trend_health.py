"""
trend_health.py — ETF Trend Health & Breadth Scorecard
------------------------------------------------------
Computes a reusable diagnostic for each ETF sleeve using existing yfinance
price series (plus optional High/Low DataFrames for exact Wilder ATR):
  1. Multi-timeframe MA slopes & alignment (weekly 10-EMA, daily 50/200-SMA)
  2. Breadth confirmation (RSP/SPY 20-day ROC & EMA trend)
  3. Credit / rate alignment (HYG/TLT, LQD/IEF, ^IRX/^TNX regime)
  4. ATR extension (distance above 50-SMA in ATR multiples)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

CASH_TICKERS = {"SGOV", "JPST", "JAAA"}
EQUITY_TICKERS = {"VUG", "VTV", "SCHD", "SPY", "QQQ", "DIA"}
BOND_TICKERS = {"LQD", "IEI", "TIP"}


@dataclass
class TrendHealthReport:
    ticker: str
    state: str          # "HEALTHY" | "STRETCHED" | "BROKEN" | "UNKNOWN"
    score: float        # 0.0 to 100.0
    sma50_slope_pct: Optional[float]
    sma200_slope_pct: Optional[float]
    ema10w_slope_pct: Optional[float]
    breadth_signal: str
    alignment_signal: str
    atr_ext_50: Optional[float]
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
            "Health Notes": self.notes,
        }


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
        return {"signal": "BROAD 🟢", "roc_pct": round(roc, 2), "healthy": True}
    if roc < -1.5 and not above_ema:
        return {"signal": "NARROW 🔴", "roc_pct": round(roc, 2), "healthy": False}
    return {"signal": "MIXED 🟡", "roc_pct": round(roc, 2), "healthy": True}


def _alignment_check(
    ticker: str,
    asset_class: str,
    rate_regime: str,
    hyg_tlt_signal: str,
    ig_spread_signal: str,
    vix_risk_off: bool,
) -> tuple[str, float, list[str]]:
    t = ticker.upper()
    ac = (asset_class or "").upper()
    notes: list[str] = []
    adj = 0.0

    credit_ok = ("BULLISH" in str(hyg_tlt_signal)) and ("BULLISH" in str(ig_spread_signal))
    hiking = "HIKING" in str(rate_regime)
    falling = "FALLING" in str(rate_regime)

    if t in CASH_TICKERS or "CASH" in ac:
        if hiking:
            adj += 5.0
            notes.append("rates hiking supports carry")
        return ("CARRY OK 🟢", adj, notes)

    if t in BOND_TICKERS or "BOND" in ac or "CREDIT" in ac or "RATES" in ac:
        if credit_ok:
            adj += 5.0
            notes.append("credit spreads confirming")
        else:
            adj -= 10.0
            notes.append("credit spread divergence")
        if t == "LQD" and hiking:
            adj -= 10.0
            notes.append("rate hiking headwind")
        elif t in {"IEI", "TIP"} and falling:
            adj += 5.0
            notes.append("falling rates tailwind")
        sig = "ALIGNED 🟢" if adj >= 0 else "HEADWIND 🔴"
        return (sig, adj, notes)

    # Equities & commodities
    if vix_risk_off:
        adj -= 15.0
        notes.append("VIX risk-off active")
    if not credit_ok:
        adj -= 10.0
        notes.append("credit not confirming")
    else:
        adj += 5.0
    if hiking and t in EQUITY_TICKERS:
        adj -= 5.0
        notes.append("hiking rate pressure")

    sig = "ALIGNED 🟢" if adj >= 0 else "DIVERGENT 🔴"
    return (sig, adj, notes)


def evaluate_trend_health(
    ticker: str,
    daily_close: pd.DataFrame,
    weekly_close: Optional[pd.DataFrame] = None,
    *,
    asset_class: str = "",
    rate_regime: str = "NEUTRAL",
    hyg_tlt_signal: str = "BULLISH",
    ig_spread_signal: str = "BULLISH",
    vix_risk_off: bool = False,
    daily_high: Optional[pd.DataFrame] = None,
    daily_low: Optional[pd.DataFrame] = None,
    stretch_atr_threshold: float = 3.0,
) -> TrendHealthReport:
    """Evaluates a single ETF's trend health, breadth, credit/rate alignment, and ATR stretch."""
    t = str(ticker).upper()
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
            notes="Insufficient bars",
        )

    curr_p = float(close.iloc[-1])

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

    breadth = evaluate_breadth_rsp_spy(daily_close)
    align_sig, align_adj, notes = _alignment_check(
        t, asset_class, rate_regime, hyg_tlt_signal, ig_spread_signal, vix_risk_off
    )

    # Base score (0-100)
    score = 50.0
    if t in CASH_TICKERS or "CASH" in (asset_class or "").upper():
        nav_63_ok = True
        if len(close) >= 63:
            p63 = float(close.iloc[-63])
            nav_63_ok = p63 <= 0 or ((curr_p - p63) / p63) * 100.0 >= -1.0
        score = (80.0 if nav_63_ok else 35.0) + align_adj
        state = "HEALTHY" if nav_63_ok else "BROKEN"
        if not nav_63_ok:
            notes.append("3M NAV drawdown > 1%")
        return TrendHealthReport(
            ticker=t,
            state=state,
            score=float(np.clip(score, 0.0, 100.0)),
            sma50_slope_pct=sma50_slope,
            sma200_slope_pct=sma200_slope,
            ema10w_slope_pct=ema10w_slope,
            breadth_signal="CASH",
            alignment_signal=align_sig,
            atr_ext_50=atr_ext_50,
            notes="; ".join(notes) if notes else "NAV stable",
        )

    # Trend & slope points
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

    # Breadth adjustment for equities
    is_equity = t in EQUITY_TICKERS or "EQUITY" in (asset_class or "").upper()
    if is_equity:
        if breadth["healthy"]:
            score += 5.0 if breadth["signal"].startswith("BROAD") else 0.0
        else:
            score -= 10.0
            notes.append(f"RSP/SPY {breadth['roc_pct']:+.2f}%")

    score = float(np.clip(score + align_adj, 0.0, 100.0))

    # Classify state
    broken = (
        (len(close) >= 200 and curr_p < float(sma200_s.iloc[-1]) and (sma200_slope or 0) < 0)
        or (not weekly_ok and (len(close) >= 50 and curr_p < float(sma50_s.iloc[-1])))
        or score < 40.0
    )
    stretched = (
        not broken
        and (
            (atr_ext_50 is not None and atr_ext_50 >= stretch_atr_threshold)
            or (is_equity and not breadth["healthy"] and score >= 55.0)
        )
    )

    if broken:
        state = "BROKEN"
    elif stretched:
        state = "STRETCHED"
        if atr_ext_50 is not None and atr_ext_50 >= stretch_atr_threshold:
            notes.append(f"extended {atr_ext_50:.1f}x ATR above 50-SMA")
    else:
        state = "HEALTHY"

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
        notes="; ".join(notes) if notes else "Trend & internals aligned",
    )


def build_trend_health_df(
    universe: Dict[str, Dict[str, Any]],
    daily_close: pd.DataFrame,
    weekly_close: Optional[pd.DataFrame] = None,
    *,
    rate_regime: str = "NEUTRAL",
    hyg_tlt_signal: str = "BULLISH",
    ig_spread_signal: str = "BULLISH",
    vix_risk_off: bool = False,
    daily_high: Optional[pd.DataFrame] = None,
    daily_low: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Builds a scorecard DataFrame across all tickers in watchlist_universe."""
    rows = []
    for ticker, meta in universe.items():
        report = evaluate_trend_health(
            ticker=ticker,
            daily_close=daily_close,
            weekly_close=weekly_close,
            asset_class=str(meta.get("asset_class", "")),
            rate_regime=rate_regime,
            hyg_tlt_signal=hyg_tlt_signal,
            ig_spread_signal=ig_spread_signal,
            vix_risk_off=vix_risk_off,
            daily_high=daily_high,
            daily_low=daily_low,
        )
        rows.append(report.to_dict())
    return pd.DataFrame(rows)
