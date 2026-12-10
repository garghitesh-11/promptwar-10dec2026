"""
AI Decision Intelligence & Natural-Language Explainer for MediSync AI.

Provides plain-language explanations for predicted shortages, root-cause
attribution, action impact comparisons, and an interactive "Ask MediSync"
Q&A engine. Uses ANTHROPIC_API_KEY or GEMINI_API_KEY via HTTPS if configured;
otherwise runs a deterministic, zero-dependency offline explainer.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Dict, Optional

import pandas as pd


def _get_secret(key: str) -> Optional[str]:
    """Read optional API key from environment or Streamlit secrets safely."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st

        return st.secrets.get(key)
    except Exception:
        return None


def active_llm_provider() -> str:
    """Detect whether an optional external LLM API key is available."""
    if _get_secret("ANTHROPIC_API_KEY"):
        return "Anthropic Claude API"
    if _get_secret("GEMINI_API_KEY"):
        return "Google Gemini API"
    return "Offline Rule-Based Intelligence Engine"


def _call_optional_llm(prompt: str) -> Optional[str]:
    """Call Anthropic or Gemini REST API using stdlib urllib if a key is set."""
    anthropic_key = _get_secret("ANTHROPIC_API_KEY")
    gemini_key = _get_secret("GEMINI_API_KEY")

    if anthropic_key:
        try:
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps(
                    {
                        "model": "claude-3-5-haiku-latest",
                        "max_tokens": 420,
                        "messages": [{"role": "user", "content": prompt}],
                    }
                ).encode("utf-8"),
                headers={
                    "x-api-key": anthropic_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                content = body.get("content", [])
                if content and isinstance(content, list):
                    return content[0].get("text")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError):
            return None

    if gemini_key:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={gemini_key}"
            )
            req = urllib.request.Request(
                url,
                data=json.dumps(
                    {"contents": [{"parts": [{"text": prompt}]}]}
                ).encode("utf-8"),
                headers={"content-type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                cands = body.get("candidates", [])
                if cands:
                    parts = cands[0].get("content", {}).get("parts", [])
                    if parts:
                        return parts[0].get("text")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError):
            return None

    return None


def explain_shortage(
    row: pd.Series,
    stockout_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
    procurement_df: pd.DataFrame,
    use_llm: bool = True,
) -> str:
    """
    Generate a structured plain-language decision brief for a selected
    (facility, medicine) pair covering WHY, WHO, and WHAT actions reduce risk.
    """
    fac_id = row["facility_id"]
    fac_name = row["facility_name"]
    med = row["medicine"]
    stock = int(row["current_stock"])
    demand = float(row["forecast_daily_demand"])
    days_rem = float(row["days_remaining"])
    trend = float(row["trend_pct"])
    lead_time = int(row["effective_lead_time"])
    spike = bool(row["spike_detected"])
    risk = row["risk_level"]
    cold_chain = bool(row["cold_chain"])

    # Related inbound transfers
    rel_transfers = (
        proposals_df[
            (proposals_df["to_facility"] == fac_id) & (proposals_df["medicine"] == med)
        ]
        if not proposals_df.empty
        else pd.DataFrame()
    )
    # Related procurement
    rel_proc = (
        procurement_df[
            (procurement_df["facility_id"] == fac_id) & (procurement_df["medicine"] == med)
        ]
        if not procurement_df.empty
        else pd.DataFrame()
    )
    # Other facilities at risk for same medicine
    peers_at_risk = stockout_df[
        (stockout_df["medicine"] == med)
        & (stockout_df["facility_id"] != fac_id)
        & (stockout_df["risk_level"].isin(["Critical", "High"]))
    ]["short_name"].tolist()

    # Deterministic template explanation (also used as context/fallback)
    why_reasons = []
    if trend > 3.0:
        why_reasons.append(f"14-day consumption trend is up **+{trend:.1f}%** vs. baseline")
    elif trend < -3.0:
        why_reasons.append(f"consumption trend shifted **{trend:.1f}%**, though buffer remains tight")
    else:
        why_reasons.append("steady baseline OPD/IPD demand continues to draw down inventory")

    if spike:
        why_reasons.append("a **recent demand spike** (>1.5σ above normal) accelerated depletion")
    if days_rem < lead_time:
        why_reasons.append(
            f"current cover (**{days_rem:.1f} days**) is shorter than supplier lead time (**{lead_time} days**)"
        )
    if cold_chain:
        why_reasons.append("requires **2–8°C cold-chain** handling, limiting emergency sourcing options")

    transfer_qty = int(rel_transfers["quantity"].sum()) if not rel_transfers.empty else 0
    transfer_days = float(rel_transfers["stockout_days_avoided"].sum()) if not rel_transfers.empty else 0.0
    transfer_saved = float(rel_transfers["cost_saved_rs"].sum()) if not rel_transfers.empty else 0.0

    if not rel_transfers.empty:
        sources = ", ".join(
            f"{r['from_name']} ({r['quantity']} units, ETA {r['eta_hours']}h)"
            for _, r in rel_transfers.iterrows()
        )
        transfer_text = (
            f"**Immediate Redistribution (Recommended First):** Transfer **{transfer_qty} units** from {sources}. "
            f"This extends stock cover by **+{transfer_days:.1f} days**, saves **₹{transfer_saved:,.0f}**, "
            f"and bridges the {lead_time}-day supplier lead time."
        )
    else:
        transfer_text = (
            "**Redistribution:** No eligible surplus batch available within cold-chain/safety constraints."
        )

    if not rel_proc.empty:
        p0 = rel_proc.iloc[0]
        proc_text = (
            f"**Supplier Procurement:** Place **{p0['priority']}** purchase order for **{int(p0['recommended_order_qty'])} units** "
            f"by **{p0['order_by_date']}** (est. **₹{p0['estimated_cost_rs']:,.0f}**) to restore 30-day safety cover."
        )
    else:
        proc_text = (
            "**Supplier Procurement:** Post-transfer stock meets reorder point; standard replenishment cycle suffices."
        )

    peers_text = (
        f"Peer facilities also strained on {med}: {', '.join(peers_at_risk)}."
        if peers_at_risk
        else f"No other facilities are in Critical/High risk for {med}."
    )

    template = (
        f"### {med} at {fac_name} — **{risk} Risk ({days_rem:.1f} days left)**\n"
        f"- **WHY it is happening:** Stock stands at **{stock} units** against forecasted demand of **{demand:.2f} units/day**. "
        + "; ".join(why_reasons).capitalize() + ".\n"
        f"- **WHICH facilities are affected:** {fac_name} faces stockout around **{row['predicted_stockout_date']}**. {peers_text}\n"
        f"- **WHAT actions reduce risk:**\n"
        f"  1. {transfer_text}\n"
        f"  2. {proc_text}"
    )

    if use_llm and (_get_secret("ANTHROPIC_API_KEY") or _get_secret("GEMINI_API_KEY")):
        llm_prompt = (
            "You are MediSync AI, a concise clinical supply-chain advisor. "
            "Rewrite and enrich the following structured analysis into a crisp 3-bullet executive brief "
            "(WHY, WHICH FACILITIES, WHAT ACTIONS & IMPACT) without changing any numbers:\n\n"
            + template
        )
        llm_out = _call_optional_llm(llm_prompt)
        if llm_out:
            return llm_out

    return template


def answer_medisync_question(
    question: str,
    stockout_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
    procurement_df: pd.DataFrame,
) -> str:
    """
    Answer natural-language questions over computed MediSync dataframes.

    Uses optional LLM if API key is present, otherwise a deterministic
    intent-routing rule engine so it always works offline.
    """
    q = (question or "").strip()
    if not q:
        return "Ask a question such as *'Which facility is at highest risk?'* or *'How much money can we save?'*"

    if _get_secret("ANTHROPIC_API_KEY") or _get_secret("GEMINI_API_KEY"):
        top_risks = stockout_df.head(6)[
            ["short_name", "medicine", "current_stock", "days_remaining", "risk_level"]
        ].to_dict("records")
        top_exp = expiry_df[expiry_df["at_risk_units"] > 0].head(5)[
            ["short_name", "medicine", "batch_id", "at_risk_units", "value_at_risk_rs", "days_to_expiry"]
        ].to_dict("records")
        top_trf = (
            proposals_df.head(5)[
                ["from_facility", "to_facility", "medicine", "quantity", "cost_saved_rs"]
            ].to_dict("records")
            if not proposals_df.empty
            else []
        )
        context = json.dumps(
            {
                "critical_count": int((stockout_df["risk_level"] == "Critical").sum()),
                "total_expiry_risk_rs": float(expiry_df["value_at_risk_rs"].sum()),
                "total_transfer_savings_rs": float(proposals_df["cost_saved_rs"].sum()) if not proposals_df.empty else 0.0,
                "top_risks": top_risks,
                "top_expiries": top_exp,
                "top_transfers": top_trf,
                "procurement_budget_rs": float(procurement_df["estimated_cost_rs"].sum()) if not procurement_df.empty else 0.0,
            },
            default=str,
        )
        llm_out = _call_optional_llm(
            f"Answer this healthcare supply-chain question concisely using ONLY the JSON data below.\n"
            f"Data: {context}\nQuestion: {q}"
        )
        if llm_out:
            return llm_out

    ql = q.lower()

    # Check if user asked about a specific medicine or alias (X/Y/Z)
    med_aliases = {"medicine x": "Amoxicillin", "medicine y": "Metformin", "medicine z": "Azithromycin"}
    for alias, real_med in med_aliases.items():
        if alias in ql:
            ql = ql + " " + real_med.lower()

    for med in stockout_df["medicine"].unique():
        if med.lower() in ql:
            sub = stockout_df[stockout_df["medicine"] == med].sort_values("days_remaining")
            lines = [f"**{med} Network Snapshot:**"]
            for _, r in sub.iterrows():
                lines.append(
                    f"- **{r['short_name']}**: {int(r['current_stock'])} units ({r['days_remaining']:.1f}d left, **{r['risk_level']}**)"
                )
            if not proposals_df.empty:
                trf = proposals_df[proposals_df["medicine"] == med]
                if not trf.empty:
                    lines.append(
                        f"\n**Recommended Transfers:** " + "; ".join(
                            f"{r['from_facility']} → {r['to_facility']} ({r['quantity']} units, saves ₹{r['cost_saved_rs']:,.0f})"
                            for _, r in trf.iterrows()
                        )
                    )
            return "\n".join(lines)

    # Check if user asked about highest risk / shortage / critical
    if any(k in ql for k in ["highest risk", "critical", "shortage", "run out", "stockout", "urgent"]):
        top = stockout_df.sort_values("days_remaining").head(5)
        fac_risk = (
            stockout_df[stockout_df["risk_level"].isin(["Critical", "High"])]
            .groupby("short_name")
            .size()
            .sort_values(ascending=False)
        )
        top_fac = f"{fac_risk.index[0]} ({fac_risk.iloc[0]} Critical/High items)" if not fac_risk.empty else "None"
        bullets = "\n".join(
            f"- **{r['short_name']} — {r['medicine']}**: **{r['days_remaining']:.1f} days** left ({int(r['current_stock'])} units, {r['risk_level']})"
            for _, r in top.iterrows()
        )
        return f"**Highest-Risk Facility:** {top_fac}\n\n**Top 5 Imminent Stockouts:**\n{bullets}"

    # Expiry / waste questions
    if any(k in ql for k in ["expir", "wast", "fefo", "spoil"]):
        exp = expiry_df[expiry_df["at_risk_units"] > 0].head(5)
        if exp.empty:
            return "No batches are currently projected to expire before consumption."
        total_val = expiry_df["value_at_risk_rs"].sum()
        total_units = int(expiry_df["at_risk_units"].sum())
        bullets = "\n".join(
            f"- **{r['batch_id']}** ({r['short_name']} — {r['medicine']}): **{int(r['at_risk_units'])} units** at risk (₹{r['value_at_risk_rs']:,.0f}, expires in {r['days_to_expiry']}d) → *{r['recommended_action']}*"
            for _, r in exp.iterrows()
        )
        return f"**Total Expiry Exposure:** {total_units} units worth **₹{total_val:,.0f}**.\n\n**Top At-Risk Batches:**\n{bullets}"

    # Transfer / redistribution / save / cost questions
    if any(k in ql for k in ["transfer", "redistribut", "save", "money", "cost", "budget", "procure", "order"]):
        saved_rs = float(proposals_df["cost_saved_rs"].sum()) if not proposals_df.empty else 0.0
        saved_units = int(proposals_df["expiry_waste_avoided_units"].sum()) if not proposals_df.empty else 0
        proc_budget = float(procurement_df["estimated_cost_rs"].sum()) if not procurement_df.empty else 0.0
        n_trf = len(proposals_df)
        n_po = len(procurement_df)
        top_t = (
            "\n".join(
                f"- **{r['proposal_id']}**: {r['from_facility']} → {r['to_facility']} | {r['medicine']} ({r['quantity']} units, saves ₹{r['cost_saved_rs']:,.0f})"
                for _, r in proposals_df.head(4).iterrows()
            )
            if not proposals_df.empty
            else "No transfers needed."
        )
        return (
            f"**Redistribution & Cost Impact:**\n"
            f"- **{n_trf} transfers proposed**, rescuing **{saved_units} near-expiry units** and saving **₹{saved_rs:,.0f}**.\n"
            f"- **Post-transfer procurement:** {n_po} purchase lines totaling **₹{proc_budget:,.0f}**.\n\n"
            f"**Top Proposals:**\n{top_t}"
        )

    # General network summary fallback
    crit_n = int((stockout_df["risk_level"] == "Critical").sum())
    high_n = int((stockout_df["risk_level"] == "High").sum())
    saved_rs = float(proposals_df["cost_saved_rs"].sum()) if not proposals_df.empty else 0.0
    return (
        f"**MediSync Network Summary:**\n"
        f"- **Critical Risks (<5d):** {crit_n} | **High Risks (<10d):** {high_n}\n"
        f"- **Expiring Value at Risk:** ₹{expiry_df['value_at_risk_rs'].sum():,.0f}\n"
        f"- **Transfer Proposals:** {len(proposals_df)} (est. savings **₹{saved_rs:,.0f}**)\n"
        f"Try asking about a specific medicine (e.g., *Amoxicillin* or *Insulin*), *'highest risk'*, *'expiring batches'*, or *'cost saved'*."
    )
