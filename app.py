"""
app.py — Streamlined Streamlit UI for Manage Portfolio (MP)
------------------------------------------------------------
Wired to mp_engine.py, trend_health.py, and the 10-ticker config.json
(including JPST).
Layout:
1. U.S. Macro Market Gauges (Weekly 10-EMA)
2. Credit Spreads & Fed Rate Monitor (^IRX, ^TNX) + read-only USD & 10Y trend note
3. Unified 10-Tier Rotation Direction & Decision Table (single ticker table)
"""

import os

import pandas as pd
import streamlit as st
import yfinance as yf

import mp_engine as eng

try:
    import trend_health as th
except ModuleNotFoundError:
    import trend as th

PORTFOLIO_VALUE = 1_000_000.0
CASH_TICKERS = {"SGOV", "JPST", "JAAA"}
DEFAULT_VIX_RISK_OFF = 25.0
VIX_CAUTION_LEVEL = 22.0

HEALTH_TAG_COLOR = {
    "HEALTHY": "🟢 HEALTHY",
    "STRETCHED": "🟡 STRETCHED",
    "BROKEN": "🔴 BROKEN",
    "UNKNOWN": "⚪ UNKNOWN",
}

HEALTH_TAG_MONO = {
    "HEALTHY": "[OK] HEALTHY",
    "STRETCHED": "[EXT] STRETCHED",
    "BROKEN": "[BRK] BROKEN",
    "UNKNOWN": "[N/A] UNKNOWN",
}

RANK_HELP = (
    "By Target % (highest first); ties break by Guidance, Score, then Priority."
)

TARGET_HELP = (
    "Normalized share of the 100% bucket from engine score weights; "
    "in RISK-OFF, 100% is split across eligible cash (SGOV/JPST/JAAA) and "
    "non-eligible/overflow sleeves (like past the first 6) get 0%."
)

WORKFLOW_GUIDE_MD = """
| Step | Program / Role | What It Does | Output / Decision |
| :--- | :--- | :--- | :--- |
| **1. Macro & Regime Check** | `app.py` + `mp_engine.py` | Evaluates weekly 10-EMA gauges (`SPY`, `QQQ`, `DIA`), 2-day `^VIX` threshold, credit spreads, and Fed rate regime. | Confirms **DCA Allowed** or **RISK-OFF** cash-park gate. |
| **2. Allocation & Ranking** | `app.py` + `mp_engine.py` | Converts engine scores into `Target (%)` weights (or 100% cash park in `SGOV` / `JPST` / `JAAA` during Risk-Off), ranks sleeves, and builds the single decision table. | `Rank`, `Target (%)`, `Guidance`, and full `Commentary`. |
| **3. Trend Diagnostics (Program 2)** | `trend_health.py` (`trend.py`) | Computes trend health states (`HEALTHY`, `STRETCHED`, `BROKEN`) and ATR stretch diagnostics folded into `app.py` commentary. | Blocks buys on `BROKEN`; flags pacing on `STRETCHED`. |
| **4. Tactical Pacing & Exits (Program 3)** | Standalone `fib.py` app | Run `fib.py` independently (local port or separate deployment) for A-B-C pivots, pullback entries, 3-tier trims (`0.618`, `1.000`, `1.618` ext), and sell-side invalidation (`0.786` / C-pivot). | Staged entry pacing, trim tiers, closeout, or exit-rally calls. |

- **Single Source of Truth:** `app.py` owns regime gates, `Target (%)` weights, and unified `Commentary`.
- **Program 2 (`trend_health.py`):** Qualifies or overrides `app.py` guidance without adding a second ticker table.
- **Program 3 (Standalone `fib.py`):** Kept decoupled from `app.py` so hosted deployments never attempt local subprocess spawns; never overwrites `app.py` weights.
- **Risk-Off Override:** Broad `RISK-OFF` parks deployable allocation in `SGOV` / `JPST` / `JAAA` and sets non-cash targets to **0%**.
- **Exit Discipline:** Honor `0.786` invalidation, C-pivot breaks, and `BROKEN` + proxy `RISK-OFF` exits ahead of targets.
"""


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_usd_yield_context():
    """
    Read-only context for US Dollar (DX-Y.NYB, fallback UUP) and 10Y Treasury Yield (^TNX).
    Does not affect MP scoring, regime gates, or target weights.
    """
    def _series_summary(symbols, label, is_yield=False):
        for sym in symbols:
            try:
                df = yf.download(
                    tickers=sym,
                    period="6mo",
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                if df is None or df.empty:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                s = df["Close"].dropna() if "Close" in df.columns else pd.Series(dtype=float)
                if len(s) < 25:
                    continue
                last_val = float(s.iloc[-1])
                ema20 = float(s.ewm(span=20, adjust=False).mean().iloc[-1])
                chg_1m = float((s.iloc[-1] / s.iloc[-22] - 1.0) * 100.0) if len(s) >= 22 else 0.0
                trend = "Firm / Above 20D" if last_val >= ema20 else "Soft / Below 20D"
                if is_yield:
                    return f"{label} ({sym}): {last_val:.2f}% ({trend}, 1M {chg_1m:+.2f} pts)"
                return f"{label} ({sym}): {last_val:.2f} ({trend}, 1M {chg_1m:+.2f}%)"
            except Exception:
                continue
        return f"{label}: unavailable"

    usd_note = _series_summary(["DX-Y.NYB", "UUP"], "USD", is_yield=False)
    tnx_note = _series_summary(["^TNX"], "10Y Yield", is_yield=True)
    return usd_note, tnx_note


def _persist_whipsaw_params(cfg, vix_thresh, lookback):
    """Updates whipsaw_params while preserving all other config.json keys."""
    prev = cfg.get("whipsaw_params", {})
    if (
        float(prev.get("vix_warning_level", DEFAULT_VIX_RISK_OFF)) != float(vix_thresh)
        or int(prev.get("momentum_lookback_days", 63)) != int(lookback)
    ):
        cfg["whipsaw_params"] = {
            **prev,
            "vix_warning_level": float(vix_thresh),
            "momentum_lookback_days": int(lookback),
        }
        eng.save_config(cfg)


def _apply_risk_off_cash_park(df_results, target_weights, broad_risk_off, credit_bullish=False):
    """
    When broad markets are RISK-OFF, parks 100% of deployable Target (%) in cash sleeves
    (SGOV / JPST / JAAA) and keeps non-cash sleeves at 0%.
    """
    if not isinstance(target_weights, dict) or not target_weights:
        tickers = (
            list(df_results["Ticker"])
            if df_results is not None and not df_results.empty and "Ticker" in df_results.columns
            else list(CASH_TICKERS)
        )
        target_weights = {t: 0.0 for t in tickers}

    if not broad_risk_off:
        return target_weights

    parked = {t: 0.0 for t in target_weights}
    active_cash = CASH_TICKERS

    cash_elig = [
        r for _, r in df_results.iterrows()
        if r["Ticker"] in active_cash and "ROTATE OUT" not in str(r["Action"])
    ]

    if cash_elig:
        raw_sum = sum(float(target_weights.get(r["Ticker"], 0.0) or 0.0) for r in cash_elig)
        if raw_sum > 0:
            for r in cash_elig:
                t = r["Ticker"]
                parked[t] = float(target_weights.get(t, 0.0) or 0.0) / raw_sum
        else:
            even = 1.0 / len(cash_elig)
            for r in cash_elig:
                parked[r["Ticker"]] = even
    else:
        parked["SGOV"] = 1.0

    return parked


def _macro_delta_color(status_str):
    text = str(status_str)
    if "RISK-OFF" in text:
        return "inverse"
    if "CONFIRM" in text or "CAUTION" in text:
        return "off"
    return "normal"


def _format_health_tag(state_str, mono_mode=False):
    key = str(state_str or "UNKNOWN").upper()
    palette = HEALTH_TAG_MONO if mono_mode else HEALTH_TAG_COLOR
    return palette.get(key, f"[N/A] {key}" if mono_mode else f"⚪ {key}")


def _build_guidance_and_commentary(
    action_str,
    health_state,
    atr_ext_str,
    health_note,
    rotate_out_note,
    alloc_val,
    broad_risk_off,
    ticker,
    macro_statuses,
    mono_mode=False,
):
    """
    Single source of truth for Guidance (BUY / SELL / HOLD) and its supporting
    Commentary, including health tag and 50d ATR stretch so no separate columns are needed.
    """
    tkr = str(ticker).upper()
    act = str(action_str or "").upper()
    hs = str(health_state or "UNKNOWN").upper()
    is_cash = tkr in CASH_TICKERS
    dia_risk_off = "RISK-OFF" in str(macro_statuses.get("DIA", ""))
    qqq_risk_off = "RISK-OFF" in str(macro_statuses.get("QQQ", ""))
    spy_risk_off = "RISK-OFF" in str(macro_statuses.get("SPY", ""))

    tag = _format_health_tag(hs, mono_mode=mono_mode)
    atr_part = f"ATR {atr_ext_str}" if atr_ext_str and atr_ext_str != "—" else ""
    prefix = f"{tag} ({atr_part})" if atr_part else tag

    reasons = [prefix]
    if health_note:
        reasons.append(str(health_note).strip())

    if "ROTATE OUT" in act:
        if rotate_out_note:
            reasons.append(f"Rule: {rotate_out_note}")
        return "SELL", " | ".join(reasons)

    if broad_risk_off and not is_cash and alloc_val == 0.0:
        reasons.append("Broad RISK-OFF cash park active; exit to JAAA/JPST/SGOV")
        return "SELL", " | ".join(reasons)

    if tkr in {"SCHD", "VTV"} and (dia_risk_off or spy_risk_off) and hs == "BROKEN":
        proxy = "DIA" if dia_risk_off else "SPY"
        reasons.insert(1, f"{proxy} RISK-OFF & trend BROKEN")
        return "SELL", " | ".join(reasons)

    if tkr == "VUG" and qqq_risk_off and hs == "BROKEN":
        reasons.insert(1, "QQQ RISK-OFF & trend BROKEN")
        return "SELL", " | ".join(reasons)

    if "ROTATE IN" in act:
        if hs == "BROKEN":
            reasons.insert(1, "Health BROKEN blocks BUY")
            return "HOLD (CAUTION)", " | ".join(reasons)
        if hs == "STRETCHED":
            reasons.insert(1, "Stretched - pace entries with standalone tactical chart")
            return "BUY (PACE)", " | ".join(reasons)
        return "BUY", " | ".join(reasons)

    if is_cash:
        reasons.append("Cash sleeve stable; carry/park role")
        return "HOLD", " | ".join(reasons)
    if hs == "BROKEN":
        reasons.insert(1, "Trend BROKEN - wait for reclaim")
        return "HOLD (CAUTION)", " | ".join(reasons)
    return "HOLD", " | ".join(reasons)


def main():
    st.set_page_config(page_title="Manage Portfolio (MP)", layout="wide")
    st.title("Manage Portfolio (MP) - Long-Term Asset Revesting Dashboard")
    st.caption(
        f"Portfolio baseline: ${PORTFOLIO_VALUE:,.0f} | "
        "Active hold: JAAA + JPST + $50,000 T-Bill (4.41% YTM, matures 4/1/27)"
    )

    cfg = eng.load_config()
    w_params = cfg.get("whipsaw_params", {})
    health_cfg = cfg.get("trend_health", {})
    universe = cfg.get("watchlist_universe", {})

    if not universe:
        st.error("watchlist_universe is empty. Check config.json and reload.")
        return

    # Sidebar controls
    st.sidebar.header("Risk & Horizon Controls")
    vix_thresh = st.sidebar.slider(
        "VIX Risk Threshold (2-Day Avg)",
        15.0,
        40.0,
        float(w_params.get("vix_warning_level", DEFAULT_VIX_RISK_OFF)),
        1.0,
    )
    st.sidebar.caption(
        f"Soft caution watch: {VIX_CAUTION_LEVEL:.0f}; hard risk-off requires 2-day avg >= {vix_thresh:.0f}."
    )
    lookback = st.sidebar.slider(
        "Return / Trend Lookback (Days)",
        20,
        252,
        int(w_params.get("momentum_lookback_days", 63)),
        1,
    )
    basis_choice = st.sidebar.selectbox(
        "Est. Total Return Basis",
        ["Annualized Run-Rate", "Period (Lookback)"],
        index=0,
    )
    return_mode = "annualized" if "Annualized" in basis_choice else "period"
    mono_badges = st.sidebar.checkbox("High-Contrast / Print Badges", value=False)

    with st.sidebar.expander("How to Read These Controls", expanded=False):
        st.markdown(
            "- **VIX Risk Threshold:** Sets the 2-day average VIX gate for broad cash parking. "
            "Lower = quicker defense (more whipsaws); higher = rides spikes longer.\n"
            "- **Return / Trend Lookback:** Window used by `mp_engine` for momentum and return math. "
            "~63 days = quarterly trend; 126-252 days = slower institutional cadence.\n"
            "- **Annualized Run-Rate:** Scales the lookback return to a 1-year pace - best for comparing "
            "against 30-day yields, though short lookbacks can look extreme.\n"
            "- **Period (Lookback):** Shows the raw cumulative return over the exact selected day count.\n"
            "- **High-Contrast / Print Badges:** Replaces emoji health tags inside `Commentary` with "
            "`[OK]` / `[EXT]` / `[BRK]` for black-and-white printing."
        )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Cache & Config Actions")

    st.sidebar.caption(
        "**Cache Reset:** Clears cached Yahoo Finance prices/yields in memory and re-fetches live data. "
        "`config.json` and your saved thresholds are untouched."
    )
    if st.sidebar.button("Reset Cache & Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.caption(
        "**Config Delete (Destructive):** Permanently deletes `config.json` from disk, clears cache, "
        "and forces `mp_engine` to recreate defaults on reload. Custom tickers/thresholds will be lost."
    )
    confirm_delete = st.sidebar.checkbox("I understand this deletes config.json", value=False)
    if st.sidebar.button("Delete config.json & Reset", disabled=not confirm_delete):
        if os.path.exists(eng.CONFIG_FILE):
            try:
                os.remove(eng.CONFIG_FILE)
            except Exception:
                pass
        st.cache_data.clear()
        st.rerun()

    _persist_whipsaw_params(cfg, vix_thresh, lookback)

    tickers = list(universe.keys())
    with st.spinner("Fetching market data and yields..."):
        daily_prices, _, weekly_prices = eng.fetch_market_data(tickers)
        yields_map = eng.fetch_30d_yields(tickers)

    if daily_prices.empty:
        st.warning("Market data returned empty from Yahoo Finance. Try refreshing.")
        return

    vix_series = (
        daily_prices["^VIX"].dropna()
        if "^VIX" in daily_prices.columns
        else pd.Series(dtype=float)
    )
    vix_level = float(vix_series.iloc[-1]) if not vix_series.empty else 15.0
    vix_2d_avg = float(vix_series.tail(2).mean()) if len(vix_series) >= 2 else vix_level
    vix_risk_off = vix_2d_avg >= vix_thresh
    vix_caution = (not vix_risk_off) and (max(vix_level, vix_2d_avg) >= VIX_CAUTION_LEVEL)

    # 1. Macro Gauges
    st.subheader("1. U.S. Macro Market Gauges (Weekly 10-EMA)")
    spy_s, spy_p, spy_e = eng.evaluate_macro_gauge_weekly(weekly_prices, "SPY", vix_2d_avg, vix_thresh)
    qqq_s, qqq_p, qqq_e = eng.evaluate_macro_gauge_weekly(weekly_prices, "QQQ", vix_2d_avg, vix_thresh)
    dia_s, dia_p, dia_e = eng.evaluate_macro_gauge_weekly(weekly_prices, "DIA", vix_2d_avg, vix_thresh)
    macro_statuses = {"SPY": spy_s, "QQQ": qqq_s, "DIA": dia_s}

    risk_off_count = sum(1 for s in macro_statuses.values() if "RISK-OFF" in s)
    broad_risk_off = vix_risk_off or risk_off_count >= 2

    vix_label = "RISK-OFF" if vix_risk_off else ("CAUTION" if vix_caution else "RISK-ON")
    vix_color = "inverse" if vix_risk_off else "off"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "^VIX",
        f"{vix_level:.2f}",
        f"2D Avg: {vix_2d_avg:.2f} | {vix_label}",
        delta_color=vix_color,
    )
    c2.metric("SPY", f"${spy_p:.2f}", f"10W EMA: ${spy_e:.2f} | {spy_s}", delta_color=_macro_delta_color(spy_s))
    c3.metric("QQQ", f"${qqq_p:.2f}", f"10W EMA: ${qqq_e:.2f} | {qqq_s}", delta_color=_macro_delta_color(qqq_s))
    c4.metric("DIA", f"${dia_p:.2f}", f"10W EMA: ${dia_e:.2f} | {dia_s}", delta_color=_macro_delta_color(dia_s))

    st.markdown("---")

    # 2. Credit Spreads & Fed Rate Monitor
    st.subheader("2. Credit Spreads & Fed Rate Monitor")
    hyg_tlt = eng.evaluate_ratio_pair(daily_prices, "HYG", "TLT")
    ig_spread = eng.evaluate_ratio_pair(daily_prices, "LQD", "IEF")
    clo_vs_ig = eng.evaluate_ratio_pair(daily_prices, "JAAA", "LQD")
    xly_xlp = eng.evaluate_ratio_pair(daily_prices, "XLY", "XLP")
    sphb_splv = eng.evaluate_ratio_pair(daily_prices, "SPHB", "SPLV")
    rate_regime, irx_now, tnx_now, rate_note = eng.evaluate_fed_rate_regime(daily_prices)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Fed Rates (13W/10Y)", f"{irx_now:.2f}% / {tnx_now:.2f}%", rate_regime, delta_color="off")
    r2.metric("IG Credit (LQD/IEF)", f"{ig_spread['ratio']}", ig_spread["signal"])
    r3.metric("CLO vs IG (JAAA/LQD)", f"{clo_vs_ig['ratio']}", clo_vs_ig["signal"])
    r4.metric("HY Credit (HYG/TLT)", f"{hyg_tlt['ratio']}", hyg_tlt["signal"])
    st.caption(rate_note)

    usd_note, tnx_note = _fetch_usd_yield_context()
    st.caption(
        f"Context only (no gate impact): {usd_note} · {tnx_note} — "
        "firm USD or rising 10Y yields can pressure equities and metals."
    )

    st.markdown("---")

    # Run all internal math in mp_engine.py
    results = [
        eng.evaluate_rotation_asset(
            t,
            info,
            daily_prices,
            yields_map,
            macro_statuses,
            vix_risk_off,
            rate_regime,
            hyg_tlt["signal"],
            ig_spread["signal"],
            clo_vs_ig["signal"],
            xly_xlp["signal"],
            sphb_splv["signal"],
            lookback_days=lookback,
            return_mode=return_mode,
        )
        for t, info in universe.items()
    ]
    df_results = pd.DataFrame(results).sort_values("Priority", ascending=True).reset_index(drop=True)

    raw_weights = eng.scores_to_target_weights(
        df_results, macro_statuses, vix_risk_off, rate_regime, ig_spread["signal"]
    )
    if not isinstance(raw_weights, dict):
        raw_weights = {t: 0.0 for t in df_results["Ticker"]}

    credit_bullish = (
        "BULLISH" in str(ig_spread.get("signal", ""))
        and "BULLISH" in str(hyg_tlt.get("signal", ""))
    )
    final_weights = _apply_risk_off_cash_park(
        df_results, raw_weights, broad_risk_off, credit_bullish=credit_bullish
    )

    # Trend Health & Breadth Scorecard (folded into Commentary)
    df_health = th.build_trend_health_df(
        universe=universe,
        daily_close=daily_prices,
        weekly_close=weekly_prices,
        health_cfg=health_cfg,
        rate_regime=rate_regime,
        hyg_tlt_signal=hyg_tlt.get("signal", "BULLISH"),
        ig_spread_signal=ig_spread.get("signal", "BULLISH"),
        vix_risk_off=bool(vix_risk_off),
    )
    health_state_map = {}
    health_notes_map = {}
    health_atr_map = {}
    if df_health is not None and not df_health.empty:
        health_state_map = dict(zip(df_health["Ticker"], df_health["Health State"]))
        health_notes_map = dict(zip(df_health["Ticker"], df_health["Health Notes"]))
        health_atr_map = dict(zip(df_health["Ticker"], df_health["ATR Ext (50d)"]))

    df_matrix = eng.build_matrix_df(df_results)[
        ["Ticker", "Rotate In When", "Rotate Out / Gate When"]
    ].rename(columns={"Rotate In When": "Rotate In", "Rotate Out / Gate When": "Rotate Out"})

    df_view = df_results.merge(df_matrix, on="Ticker", how="left")
    df_view["_alloc_val"] = df_view["Ticker"].map(
        lambda t: float(final_weights.get(t, 0.0) or 0.0)
    )
    df_view["_allocated"] = (df_view["_alloc_val"] > 0).astype(int)
    df_view["_health_state"] = df_view["Ticker"].map(
        lambda t: str(health_state_map.get(str(t).upper(), "UNKNOWN")).upper()
    )

    guided = [
        _build_guidance_and_commentary(
            act,
            hs,
            health_atr_map.get(str(tkr).upper(), "—"),
            health_notes_map.get(str(tkr).upper(), ""),
            rnote,
            alloc,
            broad_risk_off,
            tkr,
            macro_statuses,
            mono_mode=mono_badges,
        )
        for act, hs, rnote, alloc, tkr in zip(
            df_view["Action"],
            df_view["_health_state"],
            df_view["Rotate Out"].fillna(""),
            df_view["_alloc_val"],
            df_view["Ticker"],
        )
    ]
    df_view["Guidance"] = [g[0] for g in guided]
    df_view["Commentary"] = [g[1] for g in guided]

    def _guidance_rank(val):
        text = str(val)
        if text == "BUY":
            return 0
        if "PACE" in text:
            return 1
        if text == "SELL":
            return 3
        return 2

    df_view["_guidance_rank"] = df_view["Guidance"].map(_guidance_rank)
    df_view = df_view.sort_values(
        by=["_allocated", "_alloc_val", "_guidance_rank", "Score", "Priority"],
        ascending=[False, False, True, False, True],
    ).reset_index(drop=True)
    df_view["Rank"] = df_view.index + 1
    df_view["Target (%)"] = df_view["_alloc_val"].map(lambda w: f"{w * 100:.0f}%")

    # 3. Unified Rotation Direction & Single 10-Tier Decision Table
    st.subheader("3. Rotation Direction & 10-Tier Decision Table")
    direction, rationale = eng.compute_rotation_direction(
        df_results, macro_statuses, vix_risk_off, rate_regime, ig_spread["signal"]
    )

    if broad_risk_off:
        st.warning(
            f"**CASH PARK ACTIVE (Risk-Off):** {direction} - Broad markets are defensive "
            f"({risk_off_count}/3 weekly gauges Risk-Off, VIX spot {vix_level:.2f} / 2D avg {vix_2d_avg:.2f}). "
            "Hold **JAAA / JPST / SGOV / T-Bill** and keep non-cash Target (%) at **0%** until conditions clear for DCA."
        )
    else:
        caution_note = (
            f" (VIX elevated: spot {vix_level:.2f}, 2D avg {vix_2d_avg:.2f} - watching for 2-day confirmation.)"
            if vix_caution
            else ""
        )
        st.success(
            f"**DCA ALLOWED:** {direction} - {rationale} "
            f"Broad market gates have cleared; scale gradually into Target (%) allocations.{caution_note}"
        )

    keep_cols = [
        "Rank",
        "Target (%)",
        "Ticker",
        "Asset Class",
        "Guidance",
        "30 Day Yield",
        "Est. Total Return",
        "Commentary",
    ]
    df_table = df_view[keep_cols].sort_values("Rank", ascending=True).reset_index(drop=True)

    def style_guidance(val):
        text = str(val)
        if text == "BUY":
            return "background-color: #d4edda; color: #155724; font-weight: bold;"
        if "PACE" in text:
            return "background-color: #fff3cd; color: #856404; font-weight: bold;"
        if text == "SELL":
            return "background-color: #f8d7da; color: #721c24; font-weight: bold;"
        return "background-color: #e2e3e5; color: #383d41; font-weight: bold;"

    st.dataframe(
        df_table.style.map(style_guidance, subset=["Guidance"]),
        width="stretch",
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", help=RANK_HELP, width="small"),
            "Target (%)": st.column_config.TextColumn("Target (%)", help=TARGET_HELP, width="small"),
            "Commentary": st.column_config.TextColumn(
                "Commentary",
                help="Full note is in the expander below.",
                width="large",
            ),
        },
        key=f"mp_table_{direction}_{int(broad_risk_off)}_{int(mono_badges)}",
    )

    with st.expander("View Full Un-Truncated Commentary by Ticker", expanded=False):
        for _, row in df_table.iterrows():
            st.markdown(
                f"**{row['Rank']}. {row['Ticker']}** (`{row['Guidance']}`, Target {row['Target (%)']}): "
                f"{row['Commentary']}"
            )

    with st.expander("Investment Workflow Path (In-App Guide)", expanded=False):
        st.markdown(WORKFLOW_GUIDE_MD)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        st.error("App encountered an error while rendering:")
        st.exception(exc)
