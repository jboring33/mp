"""
MP.py — Final Streamlit UI for Manage Portfolio (MP)
-----------------------------------------------------
Wired to mp_engine.py and config.json (preserving pa_rule and duration_yrs).
Layout:
1. U.S. Macro Market Gauges (Weekly 10-EMA)
2. Credit Spreads & Fed Rate Monitor (^IRX, ^TNX)
3. Rotation Direction Banner & 9-Tier Rotation Matrix
4. MP Rotation Queue Table (1-9)
"""

import os
import pandas as pd
import streamlit as st
import mp_engine as eng

PORTFOLIO_VALUE = 287_000.0


def _persist_whipsaw_params(cfg, vix_thresh, lookback):
    """Updates whipsaw_params while preserving all other config.json keys."""
    prev = cfg.get("whipsaw_params", {})
    if (
        float(prev.get("vix_warning_level", 22.0)) != float(vix_thresh)
        or int(prev.get("momentum_lookback_days", 63)) != int(lookback)
    ):
        cfg["whipsaw_params"] = {
            **prev,
            "vix_warning_level": float(vix_thresh),
            "momentum_lookback_days": int(lookback),
        }
        eng.save_config(cfg)


def main():
    st.set_page_config(page_title="Manage Portfolio (MP)", layout="wide")
    st.title("Manage Portfolio (MP) — Long-Term Asset Revesting Dashboard")
    st.caption(
        "Portfolio baseline: $287,000 | Active lock: $50,000 US T-Bill (4.41% YTM) maturing April 1, 2027"
    )

    cfg = eng.load_config()
    w_params = cfg.get("whipsaw_params", {})
    universe = cfg.get("watchlist_universe", {})

    if not universe:
        st.error("watchlist_universe is empty. Check config.json and reload.")
        return

    # Sidebar controls
    st.sidebar.header("Risk & Horizon Controls")
    vix_thresh = st.sidebar.slider(
        "VIX Risk Threshold",
        15.0,
        40.0,
        float(w_params.get("vix_warning_level", 22.0)),
        1.0,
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

    if st.sidebar.button("Reset Cache & Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    if st.sidebar.button("Delete config.json & Reset"):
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

    vix_series = daily_prices["^VIX"].dropna() if "^VIX" in daily_prices.columns else pd.Series(dtype=float)
    vix_level = float(vix_series.iloc[-1]) if not vix_series.empty else 15.0
    vix_risk_off = vix_level >= vix_thresh

    # 1. Macro Gauges
    st.subheader("1. U.S. Macro Market Gauges (Weekly 10-EMA)")
    spy_s, spy_p, spy_e = eng.evaluate_macro_gauge_weekly(weekly_prices, "SPY", vix_level, vix_thresh)
    qqq_s, qqq_p, qqq_e = eng.evaluate_macro_gauge_weekly(weekly_prices, "QQQ", vix_level, vix_thresh)
    dia_s, dia_p, dia_e = eng.evaluate_macro_gauge_weekly(weekly_prices, "DIA", vix_level, vix_thresh)
    macro_statuses = {"SPY": spy_s, "QQQ": qqq_s, "DIA": dia_s}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "^VIX",
        f"{vix_level:.2f}",
        "RISK-OFF" if vix_risk_off else "RISK-ON",
        delta_color="inverse" if vix_risk_off else "off",
    )
    c2.metric("SPY", f"${spy_p:.2f}", f"10W EMA: ${spy_e:.2f} | {spy_s}")
    c3.metric("QQQ", f"${qqq_p:.2f}", f"10W EMA: ${qqq_e:.2f} | {qqq_s}")
    c4.metric("DIA", f"${dia_p:.2f}", f"10W EMA: ${dia_e:.2f} | {dia_s}")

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
    r1.metric("Fed Rate Monitor", rate_regime, f"13W: {irx_now:.2f}% | 10Y: {tnx_now:.2f}%")
    r2.metric("IG Credit (LQD/IEF)", f"{ig_spread['ratio']}", ig_spread["signal"])
    r3.metric("CLO vs IG (JAAA/LQD)", f"{clo_vs_ig['ratio']}", clo_vs_ig["signal"])
    r4.metric("HY Credit (HYG/TLT)", f"{hyg_tlt['ratio']}", hyg_tlt["signal"])
    st.caption(rate_note)

    st.markdown("---")

    # Evaluate all 9 rotation tiers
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

    target_weights = eng.scores_to_target_weights(
        df_results, macro_statuses, vix_risk_off, rate_regime, ig_spread["signal"]
    )
    df_results["Target Weight"] = df_results["Ticker"].map(
        lambda t: f"{target_weights.get(t, 0.0) * 100:.1f}%"
    )
    df_results["Target ($)"] = df_results["Ticker"].map(
        lambda t: f"${target_weights.get(t, 0.0) * PORTFOLIO_VALUE:,.0f}"
    )

    # 3. Rotation Direction Banner & 9-Tier Matrix (above the queue)
    direction, rationale = eng.compute_rotation_direction(
        df_results, macro_statuses, vix_risk_off, rate_regime, ig_spread["signal"]
    )
    eq_cap, lqd_cap = eng.compute_regime_caps(
        macro_statuses, vix_risk_off, rate_regime, ig_spread["signal"]
    )

    st.subheader("3. Rotation Direction & 9-Tier Matrix")
    st.info(
        f"**Required Direction:** {direction} — {rationale} "
        f"*(Regime Caps: Equity {eq_cap * 100:.0f}%, LQD {lqd_cap * 100:.0f}%)*"
    )
    st.dataframe(eng.build_matrix_df(df_results), use_container_width=True, hide_index=True)

    st.markdown("---")

    # 4. MP Rotation Queue Table (at the bottom)
    st.subheader("4. MP Rotation Queue (1–9)")
    cols = [
        "Priority",
        "Asset Class",
        "Ticker",
        "Name",
        "30 Day Yield",
        "Est. Total Return",
        "Score",
        "Target Weight",
        "Target ($)",
        "Action",
        "Signal Gate",
        "Price",
        "20 EMA",
        "50 SMA",
        "200 SMA",
        "20/50 Crossover",
        "50/200 Crossover",
        "Reason",
    ]
    df_queue = df_results[[c for c in cols if c in df_results.columns]]

    def style_gate(val):
        text = str(val)
        if "SAFE TO ROTATE" in text or "ROTATE IN" in text:
            return "background-color: #d4edda; color: #155724; font-weight: bold;"
        if "ROTATE OUT" in text:
            return "background-color: #f8d7da; color: #721c24; font-weight: bold;"
        return "background-color: #fff3cd; color: #856404; font-weight: bold;"

    def style_cross(val):
        text = str(val)
        if "Bullish Cross" in text:
            return "background-color: #d4edda; color: #155724; font-weight: bold;"
        if "Bearish Cross" in text:
            return "background-color: #f8d7da; color: #721c24; font-weight: bold;"
        return ""

    styled = (
        df_queue.style.map(style_gate, subset=["Signal Gate", "Action"])
        .map(style_cross, subset=["20/50 Crossover", "50/200 Crossover"])
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        st.set_page_config(page_title="Manage Portfolio (MP)", layout="wide")
        st.error("App encountered an error while rendering:")
        st.exception(exc)
