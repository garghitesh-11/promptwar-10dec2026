"""
Smart Resource Redistribution Engine for MediSync AI.

Matches shortage facilities with surplus/near-expiry donor batches while
respecting donor safety stock, cold-chain certification, truck capacity caps,
medicine criticality, and road distance/transport time.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


CRITICALITY_WEIGHT = {"High": 1.35, "Medium": 1.0, "Low": 0.75}
TRUCK_CAPACITY_UNITS = 60
SAFETY_BUFFER_DAYS = 7
TRANSPORT_COST_PER_KM = 18.0


def generate_redistribution_proposals(
    stockout_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    dist_km_df: pd.DataFrame,
    time_hrs_df: pd.DataFrame,
    truck_capacity: int = TRUCK_CAPACITY_UNITS,
    safety_buffer_days: int = SAFETY_BUFFER_DAYS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Match deficit (facility, medicine) pairs with surplus donor batches.

    Returns:
        proposals_df: Scored and ranked transfer proposals.
        blocked_df: Potential matches blocked by cold-chain or safety constraints.
    """
    fac_info = facilities_df.set_index("facility_id").to_dict("index")

    # Identify recipient deficits: days_remaining < effective_lead_time + 5 (or < 13d)
    deficits: List[Dict] = []
    surplus_capacity: Dict[Tuple[str, str], int] = {}

    for _, row in stockout_df.iterrows():
        fac_id = row["facility_id"]
        med = row["medicine"]
        demand = float(row["forecast_daily_demand"])
        stock = int(row["current_stock"])
        lead_time = int(row["effective_lead_time"])
        days_rem = float(row["days_remaining"])

        safety_stock = int(np.ceil((lead_time + safety_buffer_days) * demand))
        target_stock = int(np.ceil((lead_time + safety_buffer_days + 4) * demand))

        if days_rem < max(12.0, lead_time + 3.0) and demand > 0.05:
            need_qty = max(1, target_stock - stock)
            deficits.append(
                {
                    "facility_id": fac_id,
                    "short_name": row["short_name"],
                    "medicine": med,
                    "criticality": row["criticality"],
                    "cold_chain": bool(row["cold_chain"]),
                    "unit_cost": float(row["unit_cost"]),
                    "daily_demand": demand,
                    "days_remaining": days_rem,
                    "need_qty": need_qty,
                    "cold_chain_capable": bool(fac_info[fac_id]["cold_chain_capable"]),
                }
            )
        elif stock > safety_stock:
            surplus_capacity[(fac_id, med)] = stock - safety_stock

    # Sort deficits by urgency (lowest days remaining, highest criticality)
    deficits.sort(
        key=lambda d: (d["days_remaining"], -CRITICALITY_WEIGHT.get(d["criticality"], 1.0))
    )

    # Track remaining donor batch units & at-risk units
    if expiry_df.empty or stockout_df.empty:
        empty_blocked = pd.DataFrame(columns=["from_facility", "to_facility", "medicine", "reason"])
        return pd.DataFrame(), empty_blocked
    donor_batches = expiry_df.copy()
    donor_batches["available_at_risk"] = donor_batches["at_risk_units"].astype(int)
    donor_batches["available_qty"] = donor_batches["quantity"].astype(int)

    proposals = []
    blocked_routes = []
    prop_counter = 1

    for deficit in deficits:
        to_fac = deficit["facility_id"]
        med = deficit["medicine"]
        remaining_need = deficit["need_qty"]

        # Find candidate donors for the same medicine
        candidates = []
        for (donor_fac, d_med), avail_surplus in list(surplus_capacity.items()):
            if d_med != med or donor_fac == to_fac or avail_surplus <= 0:
                continue

            # Cold-chain constraint check
            if deficit["cold_chain"]:
                donor_cc = bool(fac_info[donor_fac]["cold_chain_capable"])
                recip_cc = deficit["cold_chain_capable"]
                if not (donor_cc and recip_cc):
                    blocked_routes.append(
                        {
                            "from_facility": donor_fac,
                            "to_facility": to_fac,
                            "medicine": med,
                            "reason": (
                                f"Cold-chain constraint: Facility {to_fac} lacks certified 2-8°C storage"
                                if not recip_cc
                                else f"Cold-chain constraint: Facility {donor_fac} lacks certified dispatch"
                            ),
                        }
                    )
                    continue

            dist_km = float(dist_km_df.loc[donor_fac, to_fac])
            eta_hrs = float(time_hrs_df.loc[donor_fac, to_fac])

            # Pick donor batches prioritizing at-risk-of-expiry stock first (FEFO)
            fac_batches = donor_batches[
                (donor_batches["facility_id"] == donor_fac)
                & (donor_batches["medicine"] == med)
                & (donor_batches["available_qty"] > 0)
            ].sort_values(
                ["available_at_risk", "days_to_expiry"], ascending=[False, True]
            )

            for b_idx, b_row in fac_batches.iterrows():
                if surplus_capacity.get((donor_fac, med), 0) <= 0:
                    break
                # Skip batches expiring too soon to even be used safely (<4 days)
                if int(b_row["days_to_expiry"]) < 4:
                    continue

                send_max = min(
                    remaining_need,
                    surplus_capacity[(donor_fac, med)],
                    int(b_row["available_qty"]),
                    truck_capacity,
                )
                if send_max <= 0:
                    continue

                expiry_saved_units = min(send_max, int(b_row["available_at_risk"]))

                # Compute composite optimization score (0-100)
                crit_w = CRITICALITY_WEIGHT.get(deficit["criticality"], 1.0)
                urgency_score = min(50.0, max(5.0, (16.0 - deficit["days_remaining"]) * 3.2 * crit_w))
                expiry_score = min(35.0, (expiry_saved_units / max(1, send_max)) * 35.0)
                distance_score = max(0.0, 15.0 - dist_km * 0.25)
                score = round(urgency_score + expiry_score + distance_score, 1)

                candidates.append(
                    {
                        "score": score,
                        "donor_fac": donor_fac,
                        "b_idx": b_idx,
                        "batch_id": b_row["batch_id"],
                        "expiry_date": b_row["expiry_date"],
                        "days_to_expiry": int(b_row["days_to_expiry"]),
                        "send_qty": int(send_max),
                        "expiry_saved_units": int(expiry_saved_units),
                        "dist_km": dist_km,
                        "eta_hrs": eta_hrs,
                    }
                )

        # Greedily select best scored donor batches until deficit is satisfied
        candidates.sort(key=lambda c: c["score"], reverse=True)
        for cand in candidates:
            if remaining_need <= 0:
                break
            donor_fac = cand["donor_fac"]
            b_idx = cand["b_idx"]
            avail_surplus = surplus_capacity.get((donor_fac, med), 0)
            avail_batch = int(donor_batches.at[b_idx, "available_qty"])
            qty = min(remaining_need, avail_surplus, avail_batch, truck_capacity)
            if qty <= 0:
                continue

            expiry_saved = min(qty, int(donor_batches.at[b_idx, "available_at_risk"]))
            unit_cost = deficit["unit_cost"]
            expiry_val_saved = round(expiry_saved * unit_cost, 2)
            # Emergency procurement surcharge avoided (~25% of order value) minus transport cost
            transport_cost = round(cand["dist_km"] * TRANSPORT_COST_PER_KM, 2)
            emergency_avoided = round(qty * unit_cost * 0.25, 2)
            net_cost_saved = round(max(0.0, expiry_val_saved + emergency_avoided - transport_cost), 2)

            days_avoided = round(qty / max(0.1, deficit["daily_demand"]), 1)

            reason_parts = [f"Prevents ~{days_avoided}d stockout at Facility {to_fac}"]
            if expiry_saved > 0:
                reason_parts.append(f"rescues {expiry_saved} near-expiry units")
            if deficit["cold_chain"]:
                reason_parts.append("cold-chain verified (2-8°C)")

            proposals.append(
                {
                    "proposal_id": f"TRF-{prop_counter:03d}",
                    "from_facility": donor_fac,
                    "from_name": fac_info[donor_fac]["short_name"],
                    "to_facility": to_fac,
                    "to_name": deficit["short_name"],
                    "medicine": med,
                    "criticality": deficit["criticality"],
                    "cold_chain": deficit["cold_chain"],
                    "quantity": int(qty),
                    "batch_id": cand["batch_id"],
                    "expiry_date": cand["expiry_date"],
                    "days_to_expiry": cand["days_to_expiry"],
                    "distance_km": cand["dist_km"],
                    "eta_hours": cand["eta_hrs"],
                    "stockout_days_avoided": days_avoided,
                    "expiry_waste_avoided_units": int(expiry_saved),
                    "expiry_value_saved_rs": expiry_val_saved,
                    "transport_cost_rs": transport_cost,
                    "cost_saved_rs": net_cost_saved,
                    "score": cand["score"],
                    "rationale": "; ".join(reason_parts),
                    "status": "Pending",
                }
            )
            prop_counter += 1
            remaining_need -= qty
            surplus_capacity[(donor_fac, med)] -= qty
            donor_batches.at[b_idx, "available_qty"] -= qty
            donor_batches.at[b_idx, "available_at_risk"] = max(
                0, int(donor_batches.at[b_idx, "available_at_risk"]) - expiry_saved
            )

    proposals_df = pd.DataFrame(proposals)
    if not proposals_df.empty:
        proposals_df = proposals_df.sort_values(["score", "cost_saved_rs"], ascending=[False, False]).reset_index(drop=True)

    blocked_df = pd.DataFrame(blocked_routes).drop_duplicates() if blocked_routes else pd.DataFrame(
        columns=["from_facility", "to_facility", "medicine", "reason"]
    )
    return proposals_df, blocked_df
