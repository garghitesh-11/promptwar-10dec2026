"""
Predictive Stockout Intelligence Engine for MediSync AI.

Combines scikit-learn LinearRegression (trend + weekday seasonality) with
Exponentially Weighted Moving Average (EWMA) to forecast daily medicine demand
with 95% confidence intervals, stock depletion curves, and risk classifications.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


RISK_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Safe": 3}


def classify_risk(days_remaining: float) -> str:
    """Classify stockout risk based on days of stock remaining."""
    if days_remaining < 5.0:
        return "Critical"
    if days_remaining < 10.0:
        return "High"
    if days_remaining < 20.0:
        return "Medium"
    return "Safe"


def forecast_pair_timeseries(
    pair_hist: pd.DataFrame,
    horizon_days: int = 30,
    demand_surge_pct: float = 0.0,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Forecast daily demand for a single (facility_id, medicine) pair.

    Uses LinearRegression on time index + weekday one-hot features blended with
    14-day EWMA to stay responsive to recent demand spikes while preserving
    weekly OPD seasonality.
    """
    df = pair_hist.sort_values("date").reset_index(drop=True)
    n = len(df)
    if n == 0:
        return pd.DataFrame(), {
            "forecast_daily": 0.0,
            "demand_std": 0.0,
            "trend_pct": 0.0,
            "spike_detected": False,
        }

    y = df["consumed_units"].to_numpy(dtype=float)
    dates = pd.to_datetime(df["date"])
    t = np.arange(n, dtype=float)
    weekdays = dates.dt.weekday.to_numpy()

    # Build feature matrix: [t, weekday_0..weekday_5] (Sunday as reference)
    X = np.zeros((n, 7), dtype=float)
    X[:, 0] = t
    for idx, wd in enumerate(weekdays):
        if wd < 6:
            X[idx, wd + 1] = 1.0

    model = LinearRegression()
    model.fit(X, y)
    fitted = np.maximum(0.0, model.predict(X))
    residuals = y - fitted
    std_resid = float(np.std(residuals)) if n > 2 else float(np.std(y))

    # EWMA captures recent shifts/spikes
    ewma_series = pd.Series(y).ewm(span=14, adjust=False).mean()
    recent_ewma = float(ewma_series.iloc[-1])
    baseline_mean = float(np.mean(y[: max(1, n // 2)]))
    recent_mean_14 = float(np.mean(y[-min(14, n):]))
    trend_pct = (
        ((recent_mean_14 - baseline_mean) / baseline_mean) * 100.0
        if baseline_mean > 0.05
        else 0.0
    )

    # Spike detection: last 7 days max > mean + 1.6 * std
    hist_mean = float(np.mean(y))
    hist_std = float(np.std(y))
    spike_detected = bool(
        n >= 10 and np.max(y[-10:]) > (hist_mean + 1.5 * max(hist_std, 0.2))
    )

    last_date = dates.iloc[-1].date()
    surge_mult = max(0.1, 1.0 + demand_surge_pct / 100.0)

    future_rows = []
    for step in range(1, horizon_days + 1):
        f_date = last_date + timedelta(days=step)
        f_t = float(n - 1 + step)
        f_x = np.zeros((1, 7), dtype=float)
        f_x[0, 0] = f_t
        if f_date.weekday() < 6:
            f_x[0, f_date.weekday() + 1] = 1.0

        lr_pred = max(0.0, float(model.predict(f_x)[0]))
        # Blend 60% regression (trend+seasonality) and 40% recent EWMA
        blended = max(0.0, (0.60 * lr_pred + 0.40 * recent_ewma) * surge_mult)
        # Confidence interval widens gently with horizon
        ci_half = 1.96 * std_resid * np.sqrt(1.0 + step / 45.0) * surge_mult
        future_rows.append(
            {
                "date": f_date,
                "forecast_daily": round(blended, 3),
                "ci_lower": round(max(0.0, blended - ci_half), 3),
                "ci_upper": round(blended + ci_half, 3),
            }
        )

    fc_df = pd.DataFrame(future_rows)
    avg_forecast = float(fc_df["forecast_daily"].mean()) if not fc_df.empty else 0.0

    meta = {
        "forecast_daily": round(avg_forecast, 3),
        "demand_std": round(std_resid * surge_mult, 3),
        "trend_pct": round(trend_pct, 1),
        "spike_detected": spike_detected,
    }
    return fc_df, meta


def compute_stockout_intelligence(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    history_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    ref_date: date,
    demand_surge_pct: float = 0.0,
    supplier_delay_days: int = 0,
) -> pd.DataFrame:
    """
    Compute current stock, forecasted daily demand, days remaining, predicted
    stockout date, and risk level for all (facility, medicine) combinations.
    """
    stock_agg = (
        batches_df.groupby(["facility_id", "medicine"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "current_stock"})
    )

    fac_lookup = facilities_df.set_index("facility_id").to_dict("index")
    med_lookup = medicines_df.set_index("medicine").to_dict("index")

    rows = []
    for fac_id, fac_info in fac_lookup.items():
        for med, med_info in med_lookup.items():
            pair_hist = history_df[
                (history_df["facility_id"] == fac_id) & (history_df["medicine"] == med)
            ]
            _, meta = forecast_pair_timeseries(
                pair_hist, horizon_days=30, demand_surge_pct=demand_surge_pct
            )
            stock_match = stock_agg[
                (stock_agg["facility_id"] == fac_id) & (stock_agg["medicine"] == med)
            ]
            current_stock = int(stock_match["current_stock"].iloc[0]) if not stock_match.empty else 0

            daily_demand = meta["forecast_daily"]
            if daily_demand > 0.01:
                days_remaining = round(current_stock / daily_demand, 1)
            else:
                days_remaining = 999.0

            effective_lead_time = int(med_info["lead_time_days"]) + int(supplier_delay_days)
            risk_level = classify_risk(days_remaining)

            # Escalate risk if stock runs out before delayed supplier replenishment can arrive
            if supplier_delay_days > 0 and days_remaining < effective_lead_time:
                if days_remaining < 5.0:
                    risk_level = "Critical"
                elif days_remaining < effective_lead_time and risk_level == "Medium":
                    risk_level = "High"

            capped_days = min(int(round(days_remaining)), 365)
            stockout_date = ref_date + timedelta(days=capped_days)

            rows.append(
                {
                    "facility_id": fac_id,
                    "facility_name": fac_info["name"],
                    "short_name": fac_info["short_name"],
                    "facility_type": fac_info["facility_type"],
                    "cold_chain_capable": bool(fac_info["cold_chain_capable"]),
                    "medicine": med,
                    "alias": med_info["alias"],
                    "criticality": med_info["criticality"],
                    "cold_chain": bool(med_info["cold_chain"]),
                    "unit_cost": float(med_info["unit_cost"]),
                    "lead_time_days": int(med_info["lead_time_days"]),
                    "effective_lead_time": effective_lead_time,
                    "current_stock": current_stock,
                    "forecast_daily_demand": round(daily_demand, 2),
                    "demand_std": meta["demand_std"],
                    "trend_pct": meta["trend_pct"],
                    "spike_detected": meta["spike_detected"],
                    "days_remaining": days_remaining,
                    "predicted_stockout_date": stockout_date,
                    "stockout_before_restock": bool(days_remaining < effective_lead_time),
                    "risk_level": risk_level,
                    "risk_rank": RISK_ORDER[risk_level],
                }
            )

    df = pd.DataFrame(rows)
    return df.sort_values(["risk_rank", "days_remaining", "criticality"]).reset_index(drop=True)


def build_depletion_curve(
    pair_hist: pd.DataFrame,
    current_stock: int,
    horizon_days: int = 30,
    demand_surge_pct: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build historical consumption + projected stock depletion trajectory
    (with upper/lower confidence bounds) for visualization.
    """
    fc_df, _ = forecast_pair_timeseries(
        pair_hist, horizon_days=horizon_days, demand_surge_pct=demand_surge_pct
    )
    if fc_df.empty:
        return pair_hist, fc_df

    stock_mid = []
    stock_low = []
    stock_high = []
    rem_mid = float(current_stock)
    rem_low = float(current_stock)   # faster depletion (ci_upper demand)
    rem_high = float(current_stock)  # slower depletion (ci_lower demand)

    for _, row in fc_df.iterrows():
        rem_mid = max(0.0, rem_mid - row["forecast_daily"])
        rem_low = max(0.0, rem_low - row["ci_upper"])
        rem_high = max(0.0, rem_high - row["ci_lower"])
        stock_mid.append(round(rem_mid, 1))
        stock_low.append(round(rem_low, 1))
        stock_high.append(round(rem_high, 1))

    fc_df["projected_stock"] = stock_mid
    fc_df["stock_optimistic"] = stock_high
    fc_df["stock_pessimistic"] = stock_low
    return pair_hist.sort_values("date"), fc_df
