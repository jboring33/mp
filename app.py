def _build_guidance_and_commentary(
    action_str,
    health_state,
    health_note,
    rotate_out_note,
    alloc_val,
    broad_risk_off,
    ticker,
    macro_statuses,
):
    """
    Single source of truth for Guidance (BUY / SELL / HOLD) and its supporting
    Commentary so the row never contradicts itself.
    """
    tkr = str(ticker).upper()
    act = str(action_str or "").upper()
    hs = str(health_state or "UNKNOWN").upper()
    is_cash = tkr in CASH_TICKERS
    dia_risk_off = "RISK-OFF" in str(macro_statuses.get("DIA", ""))
    qqq_risk_off = "RISK-OFF" in str(macro_statuses.get("QQQ", ""))
    spy_risk_off = "RISK-OFF" in str(macro_statuses.get("SPY", ""))

    reasons = []
    if health_note:
        reasons.append(str(health_note).strip())

    # 1. Explicit SELL conditions
    if "ROTATE OUT" in act:
        if rotate_out_note:
            reasons.append(f"Rule: {rotate_out_note}")
        return "SELL", " | ".join(reasons) or "Engine flagged ROTATE OUT."

    if broad_risk_off and not is_cash and alloc_val == 0.0:
        return "SELL", "Broad market RISK-OFF cash park active; exit to JAAA/JPST/SGOV."

    # Equity benchmark alignment (e.g., SCHD/VTV vs DIA/SPY, VUG vs QQQ)
    if tkr in {"SCHD", "VTV"} and (dia_risk_off or spy_risk_off) and hs == "BROKEN":
        proxy = "DIA" if dia_risk_off else "SPY"
        reasons.insert(0, f"{proxy} RISK-OFF & trend BROKEN")
        return "SELL", " | ".join(reasons)

    if tkr == "VUG" and qqq_risk_off and hs == "BROKEN":
        reasons.insert(0, "QQQ RISK-OFF & trend BROKEN")
        return "SELL", " | ".join(reasons)

    # 2. BUY conditions (only when Trend Health does not contradict)
    if "ROTATE IN" in act:
        if hs == "BROKEN":
            reasons.insert(0, "Health BROKEN blocks BUY")
            return "HOLD (CAUTION)", " | ".join(reasons)
        if hs == "STRETCHED":
            reasons.insert(0, "Stretched — pace entries in fib_app")
            return "BUY (PACE)", " | ".join(reasons)
        return "BUY", " | ".join(reasons) or "Trend & macro gates aligned."

    # 3. Default HOLD
    if is_cash:
        return "HOLD", " | ".join(reasons) or "Cash sleeve stable; carry/park role."
    if hs == "BROKEN":
        reasons.insert(0, "Trend BROKEN — wait for reclaim")
        return "HOLD (CAUTION)", " | ".join(reasons)
    return "HOLD", " | ".join(reasons) or "No rotation trigger."
