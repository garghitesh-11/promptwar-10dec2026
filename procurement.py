"""
Intelligent Procurement Planning Engine for MediSync AI.

Computes post-redistribution net stock positions, z-score safety stock,
reorder points, order quantities, order-by deadlines, and budget summaries.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict

import numpy as np
import pandas as pd


Z_SCORES: Dict[str, float] = {
    "High": 1.96,    # ~97.5% service level
    "Medium": 1.65,  # ~95.0% service level
    "Low": 1.28,     # ~90.0% service level
}


def compute_procurement_plan(
    stockout_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
    approval_states: Dict[str, str],
    ref_date: date,
    include_pending_transfers: bool = True,
    target_cover_days: int = 30,
) -> pd.DataFrame:
    """
    Calculate recommended purchase orders for gaps remaining after redistribution.

    Reorder Point (ROP) = Lead-Time Demand + Z * sigma_d * sqrt(Lead Time).
    If projected stock after inbound/outbound transfers falls below ROP,
    recommend ordering enough to restore stock to `target_cover_days` + safety stock.
    """
    inbound_map: Dict[tuple, int] = {}
    outbound_map: Dict[tuple, int] = {}

    if not proposals_df.empty:
        for _, p in proposals_df.iterrows():
            pid = p["proposal_id"]
            status = approval_states.get(pid, p.get("status", "Pending"))
            active = (status == "Approved") or (include_pending_transfers and status == "Pending")
            if not active:
                continue
            qty = int(p["quantity"])
            in_key = (p["to_facility"], p["medicine"])
            out_key = (p["from_facility"], p["medicine"])
            inbound_map[in_key] = inbound_map.get(in_key, 0) + qty
            outbound_map[out_key] = outbound_map.get(out_key, 0) + qty

    rows = []
    for _, row in stockout_df.iterrows():
        fac_id = row["facility_id"]
        med = row["medicine"]
        demand = float(row["forecast_daily_demand"])
        if demand <= 0.01:
            continue

        demand_std = float(row["demand_std"])
        lead_time = int(row["effective_lead_time"])
        crit = row["criticality"]
        z = Z_SCORES.get(crit, 1.65)

        inbound = inbound_map.get((fac_id, med), 0)
        outbound = outbound_map.get((fac_id, med), 0)
        current_stock = int(row["current_stock"])
        net_stock = max(0, current_stock + inbound - outbound)

        lead_time_demand = demand * lead_time
        review_cycle_demand = demand * 7  # 7-day procurement review cycle buffer
        safety_stock = z * demand_std * np.sqrt(max(1, lead_time))
        reorder_point = int(np.ceil(lead_time_demand + review_cycle_demand + safety_stock))

        if net_stock < reorder_point:
            target_stock = int(np.ceil(demand * target_cover_days + safety_stock))
            order_qty = max(1, target_stock - net_stock)
            net_days_cover = net_stock / demand
            # Order-by date: days until net_stock reaches lead_time_demand (or today if overdue)
            buffer_days = max(0, int(np.floor(net_days_cover - lead_time)))
            order_by = ref_date + timedelta(days=buffer_days)

            if buffer_days <= 1 or crit == "High" and net_days_cover < lead_time:
                priority = "Urgent"
            elif buffer_days <= 5:
                priority = "High"
            else:
                priority = "Standard"

            est_cost = round(order_qty * float(row["unit_cost"]), 2)
            rows.append(
                {
                    "facility_id": fac_id,
                    "facility_name": row["short_name"],
                    "medicine": med,
                    "criticality": crit,
                    "cold_chain": bool(row["cold_chain"]),
                    "current_stock": current_stock,
                    "net_transfer_delta": inbound - outbound,
                    "post_transfer_stock": net_stock,
                    "forecast_daily_demand": round(demand, 2),
                    "lead_time_days": lead_time,
                    "safety_stock": int(np.ceil(safety_stock)),
                    "reorder_point": reorder_point,
                    "recommended_order_qty": order_qty,
                    "order_by_date": order_by,
                    "unit_cost_rs": float(row["unit_cost"]),
                    "estimated_cost_rs": est_cost,
                    "priority": priority,
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    prio_order = {"Urgent": 0, "High": 1, "Standard": 2}
    df["prio_rank"] = df["priority"].map(prio_order).fillna(3)
    return df.sort_values(["prio_rank", "estimated_cost_rs"], ascending=[True, False]).drop(columns=["prio_rank"]).reset_index(drop=True)
