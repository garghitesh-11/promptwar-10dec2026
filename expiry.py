"""
Medicine Expiry Intelligence Engine (FEFO Logic) for MediSync AI.

Simulates First-Expired-First-Out (FEFO) consumption across batches per
(facility, medicine) to quantify units and monetary value at expiry risk,
and prescribes batch-level mitigation actions.
"""

from __future__ import annotations

from datetime import date

import pandas as pd


def compute_expiry_intelligence(
    batches_df: pd.DataFrame,
    stockout_df: pd.DataFrame,
    ref_date: date,
) -> pd.DataFrame:
    """
    Evaluate every inventory batch using FEFO consumption simulation.

    Batches for the same (facility_id, medicine) are sorted by expiry_date
    ascending. Daily consumption drains the earliest-expiring batch first.
    Any units remaining in a batch on its expiry_date are flagged as at-risk.
    """
    demand_lookup = stockout_df.set_index(["facility_id", "medicine"])[
        ["forecast_daily_demand", "unit_cost", "facility_name", "short_name", "criticality", "cold_chain"]
    ].to_dict("index")

    # Determine which medicines have an active deficit at another facility
    deficit_meds = set(
        stockout_df[stockout_df["days_remaining"] < 14.0]["medicine"].unique()
    )

    records = []
    for (fac_id, med), group in batches_df.groupby(["facility_id", "medicine"]):
        info = demand_lookup.get((fac_id, med), {})
        daily_demand = float(info.get("forecast_daily_demand", 0.0))
        unit_cost = float(info.get("unit_cost", 0.0))
        fac_name = info.get("facility_name", fac_id)
        short_name = info.get("short_name", fac_id)
        criticality = info.get("criticality", "Medium")
        cold_chain = bool(info.get("cold_chain", False))

        group_sorted = group.sort_values("expiry_date").reset_index(drop=True)
        # Track cumulative day offset when earlier FEFO batches finish
        day_cursor = 0.0

        for _, row in group_sorted.iterrows():
            qty = int(row["quantity"])
            exp_date = row["expiry_date"]
            days_to_expiry = max(0, (exp_date - ref_date).days)

            if daily_demand <= 0.01:
                consumed_before_exp = 0.0
                at_risk_units = qty
            else:
                # Available consumption days for this batch before it expires
                active_window_days = max(0.0, float(days_to_expiry) - day_cursor)
                max_consumable = active_window_days * daily_demand
                consumed_before_exp = min(float(qty), max_consumable)
                at_risk_units = max(0, int(round(qty - consumed_before_exp)))
                day_cursor += qty / daily_demand

            value_at_risk = round(at_risk_units * unit_cost, 2)

            if days_to_expiry <= 30:
                expiry_bucket = "<= 30 Days"
            elif days_to_expiry <= 60:
                expiry_bucket = "31-60 Days"
            elif days_to_expiry <= 90:
                expiry_bucket = "61-90 Days"
            else:
                expiry_bucket = "> 90 Days"

            # Recommended action per batch
            if at_risk_units > 0:
                if med in deficit_meds and days_to_expiry >= 5:
                    action = "Transfer to Deficit Facility"
                elif days_to_expiry <= 30:
                    action = "Donate / Rapid Clinical Use"
                elif days_to_expiry <= 60:
                    action = "Discount / Return to Supplier"
                else:
                    action = "Use-First (FEFO Priority)"
            else:
                if days_to_expiry <= 45:
                    action = "Use-First (FEFO Priority)"
                else:
                    action = "Normal Consumption"

            records.append(
                {
                    "batch_id": row["batch_id"],
                    "facility_id": fac_id,
                    "facility_name": fac_name,
                    "short_name": short_name,
                    "medicine": med,
                    "criticality": criticality,
                    "cold_chain": cold_chain,
                    "quantity": qty,
                    "expiry_date": exp_date,
                    "days_to_expiry": days_to_expiry,
                    "expiry_bucket": expiry_bucket,
                    "forecast_daily_demand": round(daily_demand, 2),
                    "expected_consumed": int(round(consumed_before_exp)),
                    "at_risk_units": at_risk_units,
                    "unit_cost": unit_cost,
                    "value_at_risk_rs": value_at_risk,
                    "recommended_action": action,
                }
            )

    cols = [
        "batch_id", "facility_id", "facility_name", "short_name", "medicine",
        "criticality", "cold_chain", "quantity", "expiry_date", "days_to_expiry",
        "expiry_bucket", "forecast_daily_demand", "expected_consumed",
        "at_risk_units", "unit_cost", "value_at_risk_rs", "recommended_action",
    ]
    df = pd.DataFrame(records, columns=cols)
    if df.empty:
        return df
    return df.sort_values(["at_risk_units", "days_to_expiry"], ascending=[False, True]).reset_index(drop=True)
