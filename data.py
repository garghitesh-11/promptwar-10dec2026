"""
Simulated Healthcare Supply-Chain Data Generator for MediSync AI.

Generates reproducible, realistic facility metadata, distance/transport matrices,
medicine catalog, 90-day daily consumption histories (with trend, weekly seasonality,
noise, and demand spikes), and batch-level inventory including the A/B/C showcase
scenario and additional multi-facility shortage, surplus, and near-expiry cases.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, Tuple

import numpy as np
import pandas as pd


SEED = 42
REFERENCE_DATE = date(2026, 12, 10)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(2.0 * r * np.arcsin(np.sqrt(a)))


def get_facilities() -> pd.DataFrame:
    """Return 6 simulated healthcare facilities in the Punjab/Chandigarh region."""
    rows = [
        {
            "facility_id": "A",
            "name": "Facility A — District Hospital Mohali",
            "short_name": "A (Mohali DH)",
            "facility_type": "District Hospital",
            "region": "Mohali, Punjab",
            "lat": 30.7046,
            "lon": 76.7179,
            "cold_chain_capable": True,
            "bed_capacity": 220,
        },
        {
            "facility_id": "B",
            "name": "Facility B — CHC Kharar",
            "short_name": "B (Kharar CHC)",
            "facility_type": "CHC",
            "region": "Kharar, Punjab",
            "lat": 30.7463,
            "lon": 76.6469,
            "cold_chain_capable": True,
            "bed_capacity": 60,
        },
        {
            "facility_id": "C",
            "name": "Facility C — PHC Zirakpur",
            "short_name": "C (Zirakpur PHC)",
            "facility_type": "PHC",
            "region": "Zirakpur, Punjab",
            "lat": 30.6425,
            "lon": 76.8173,
            "cold_chain_capable": True,
            "bed_capacity": 30,
        },
        {
            "facility_id": "D",
            "name": "Facility D — City Clinic Sector 22",
            "short_name": "D (Sec-22 Clinic)",
            "facility_type": "City Clinic",
            "region": "Chandigarh",
            "lat": 30.7333,
            "lon": 76.7794,
            "cold_chain_capable": True,
            "bed_capacity": 25,
        },
        {
            "facility_id": "E",
            "name": "Facility E — District Hospital Rupnagar",
            "short_name": "E (Rupnagar DH)",
            "facility_type": "District Hospital",
            "region": "Rupnagar, Punjab",
            "lat": 30.9661,
            "lon": 76.5231,
            "cold_chain_capable": True,
            "bed_capacity": 180,
        },
        {
            "facility_id": "F",
            "name": "Facility F — PHC Kurali",
            "short_name": "F (Kurali PHC)",
            "facility_type": "PHC",
            "region": "Kurali, Punjab",
            "lat": 30.8286,
            "lon": 76.5789,
            "cold_chain_capable": False,  # Lacks cold-chain backup for inbound/outbound validation
            "bed_capacity": 20,
        },
    ]
    return pd.DataFrame(rows)


def get_distance_matrices(facilities_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute road distance (km) and estimated transport time (hours) matrices.

    Applies a 1.25x road-winding factor over Haversine distance and 38 km/h
    regional medical van speed plus 0.35 hours dispatch/handover overhead.
    """
    ids = facilities_df["facility_id"].tolist()
    n = len(ids)
    dist_mat = np.zeros((n, n), dtype=float)
    time_mat = np.zeros((n, n), dtype=float)

    coords = list(zip(facilities_df["lat"], facilities_df["lon"]))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            km = round(_haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1]) * 1.25, 1)
            hrs = round(km / 38.0 + 0.35, 2)
            dist_mat[i, j] = km
            time_mat[i, j] = hrs

    dist_df = pd.DataFrame(dist_mat, index=ids, columns=ids)
    time_df = pd.DataFrame(time_mat, index=ids, columns=ids)
    return dist_df, time_df


def get_medicines() -> pd.DataFrame:
    """Return catalog of 12 essential medicines with clinical and supply attributes."""
    rows = [
        {"medicine": "Amoxicillin", "alias": "Medicine X", "category": "Antibiotic", "unit_cost": 48.0, "criticality": "High", "lead_time_days": 7, "cold_chain": False},
        {"medicine": "Metformin", "alias": "Medicine Y", "category": "Antidiabetic", "unit_cost": 36.0, "criticality": "High", "lead_time_days": 6, "cold_chain": False},
        {"medicine": "Azithromycin", "alias": "Medicine Z", "category": "Antibiotic", "unit_cost": 72.0, "criticality": "Medium", "lead_time_days": 8, "cold_chain": False},
        {"medicine": "Paracetamol", "alias": "", "category": "Analgesic", "unit_cost": 18.0, "criticality": "Medium", "lead_time_days": 4, "cold_chain": False},
        {"medicine": "Insulin", "alias": "", "category": "Hormone", "unit_cost": 320.0, "criticality": "High", "lead_time_days": 10, "cold_chain": True},
        {"medicine": "ORS", "alias": "", "category": "Electrolyte", "unit_cost": 22.0, "criticality": "Medium", "lead_time_days": 5, "cold_chain": False},
        {"medicine": "Amlodipine", "alias": "", "category": "Antihypertensive", "unit_cost": 28.0, "criticality": "Medium", "lead_time_days": 6, "cold_chain": False},
        {"medicine": "Salbutamol", "alias": "", "category": "Bronchodilator", "unit_cost": 115.0, "criticality": "High", "lead_time_days": 8, "cold_chain": False},
        {"medicine": "Atorvastatin", "alias": "", "category": "Cardiovascular", "unit_cost": 54.0, "criticality": "Low", "lead_time_days": 7, "cold_chain": False},
        {"medicine": "Pantoprazole", "alias": "", "category": "Gastrointestinal", "unit_cost": 34.0, "criticality": "Low", "lead_time_days": 5, "cold_chain": False},
        {"medicine": "Ceftriaxone", "alias": "", "category": "Antibiotic (IV)", "unit_cost": 145.0, "criticality": "High", "lead_time_days": 9, "cold_chain": False},
        {"medicine": "Oxytocin", "alias": "", "category": "Obstetric", "unit_cost": 95.0, "criticality": "High", "lead_time_days": 9, "cold_chain": True},
    ]
    return pd.DataFrame(rows)


def generate_consumption_history(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    days: int = 90,
    ref_date: date = REFERENCE_DATE,
) -> pd.DataFrame:
    """
    Generate 90 days of daily consumption per (facility, medicine).

    Includes facility scale factor, weekly OPD seasonality (Mon-Sat peaks, Sun dip),
    gradual trend, Gaussian noise, and targeted demand spikes so predictive models
    detect rising demand before stockouts occur.
    """
    rng = np.random.default_rng(SEED)
    start_date = ref_date - timedelta(days=days - 1)
    dates = [start_date + timedelta(days=i) for i in range(days)]

    facility_scale = {"A": 1.35, "B": 1.0, "C": 0.75, "D": 0.85, "E": 1.25, "F": 0.65}
    med_base = {
        "Amoxicillin": 1.15,
        "Metformin": 2.1,
        "Azithromycin": 1.5,
        "Paracetamol": 4.2,
        "Insulin": 1.8,
        "ORS": 3.4,
        "Amlodipine": 2.3,
        "Salbutamol": 1.7,
        "Atorvastatin": 1.9,
        "Pantoprazole": 2.6,
        "Ceftriaxone": 1.6,
        "Oxytocin": 1.2,
    }

    # Explicit overrides for clean, crisp A/B/C showcase & multi-facility demo behavior
    pair_overrides: Dict[Tuple[str, str], Tuple[float, float, bool]] = {
        # (facility_id, medicine): (base_daily, slope_per_day, has_recent_spike)
        ("A", "Amoxicillin"): (0.95, 0.005, True),   # ~1.25-1.35/day recently -> 5 units = ~4 days!
        ("B", "Amoxicillin"): (1.15, 0.000, False),  # 100 units = huge surplus, part expiring soon
        ("C", "Amoxicillin"): (0.85, 0.001, False),  # 20 units = ~22 days (Safe)
        ("A", "Metformin"): (1.90, 0.002, False),    # 80 units = ~40 days (Surplus)
        ("B", "Metformin"): (2.15, 0.006, True),     # 10 units = ~4 days (Critical!)
        ("C", "Metformin"): (1.55, 0.002, False),    # 15 units = ~9 days (High risk)
        ("A", "Azithromycin"): (1.20, 0.001, False), # 20 units = ~16 days (Medium)
        ("B", "Azithromycin"): (2.40, 0.005, False), # 15 units = ~5.5 days (High risk)
        ("C", "Azithromycin"): (1.10, 0.000, False), # 120 units = ~109 days (Surplus + near expiry)
        ("D", "Insulin"): (2.20, 0.008, True),       # Low stock -> Critical cold-chain
        ("E", "Insulin"): (1.40, 0.000, False),      # Large surplus
        ("E", "Ceftriaxone"): (1.20, 0.000, False),  # Expiring stock
        ("A", "Ceftriaxone"): (2.90, 0.009, True),   # High demand, low stock
        ("D", "Salbutamol"): (2.40, 0.007, True),    # Critical
        ("B", "Salbutamol"): (1.10, 0.000, False),   # Surplus
        ("F", "ORS"): (2.80, 0.006, False),          # Low stock
        ("C", "ORS"): (1.50, 0.000, False),          # Large surplus + near expiry
        ("A", "Oxytocin"): (1.40, 0.000, False),     # Surplus cold-chain
        ("C", "Oxytocin"): (1.80, 0.005, False),     # Low stock cold-chain
    }

    weekday_weights = {0: 1.15, 1: 1.10, 2: 1.05, 3: 1.05, 4: 1.08, 5: 0.95, 6: 0.62}

    records = []
    for fac_id in facilities_df["facility_id"]:
        for med in medicines_df["medicine"]:
            if (fac_id, med) in pair_overrides:
                base, slope, spike_flag = pair_overrides[(fac_id, med)]
            else:
                base = med_base[med] * facility_scale[fac_id]
                slope = float(rng.uniform(-0.001, 0.004))
                spike_flag = bool(rng.random() < 0.15)

            # Random spike window if flagged
            spike_days = set()
            if spike_flag:
                spike_start = int(rng.integers(days - 18, days - 6))
                spike_days = set(range(spike_start, min(days, spike_start + 4)))

            for day_idx, dt in enumerate(dates):
                wd = dt.weekday()
                expected = (base + slope * day_idx) * weekday_weights[wd]
                if day_idx in spike_days:
                    expected *= 1.48
                noisy = expected + rng.normal(0.0, max(0.18, expected * 0.14))
                qty = max(0.0, round(float(noisy), 2))
                records.append(
                    {
                        "date": dt,
                        "facility_id": fac_id,
                        "medicine": med,
                        "consumed_units": qty,
                    }
                )

    return pd.DataFrame(records)


def generate_inventory_batches(ref_date: date = REFERENCE_DATE) -> pd.DataFrame:
    """
    Generate current batch-level inventory across all 6 facilities and 12 medicines.

    Explicitly encodes:
    - Brief's exact Example Scenario (A/B/C):
      Medicine X (Amoxicillin): A=5, B=100 (40 near expiry), C=20
      Medicine Y (Metformin):   A=80, B=10, C=15
      Medicine Z (Azithromycin): A=20, B=15, C=120 (45 near expiry)
    - Additional shortage, surplus, cold-chain, and near-expiry scenarios.
    """
    rng = np.random.default_rng(SEED + 7)

    # Explicit scenario batches
    explicit_batches = [
        # --- EXAMPLE SCENARIO A/B/C ---
        # Medicine X = Amoxicillin (A=5, B=100, C=20)
        ("A", "Amoxicillin", 5, "AMX-A101", 95),
        ("B", "Amoxicillin", 40, "AMX-B201-EXP", 18),   # Near expiry!
        ("B", "Amoxicillin", 60, "AMX-B202", 160),
        ("C", "Amoxicillin", 20, "AMX-C301", 110),

        # Medicine Y = Metformin (A=80, B=10, C=15)
        ("A", "Metformin", 25, "MET-A101", 42),
        ("A", "Metformin", 55, "MET-A102", 180),
        ("B", "Metformin", 10, "MET-B201", 75),        # Critical low!
        ("C", "Metformin", 15, "MET-C301", 85),        # High risk

        # Medicine Z = Azithromycin (A=20, B=15, C=120)
        ("A", "Azithromycin", 20, "AZM-A101", 120),
        ("B", "Azithromycin", 15, "AZM-B201", 95),     # High risk
        ("C", "Azithromycin", 45, "AZM-C301-EXP", 22), # Near expiry!
        ("C", "Azithromycin", 75, "AZM-C302", 175),

        # --- ADDITIONAL REALISTIC SCENARIOS ---
        # Insulin (cold-chain): D critical (7), E surplus (110, 35 near expiry), F low (12)
        ("D", "Insulin", 7, "INS-D401", 65),
        ("E", "Insulin", 35, "INS-E501-EXP", 20),
        ("E", "Insulin", 75, "INS-E502", 140),
        ("F", "Insulin", 12, "INS-F601", 70),
        ("A", "Insulin", 55, "INS-A103", 130),
        ("B", "Insulin", 38, "INS-B203", 90),
        ("C", "Insulin", 28, "INS-C303", 110),

        # Ceftriaxone: A critical (9), E surplus with near-expiry (115)
        ("A", "Ceftriaxone", 9, "CEF-A101", 88),
        ("E", "Ceftriaxone", 50, "CEF-E501-EXP", 24),
        ("E", "Ceftriaxone", 65, "CEF-E502", 155),
        ("B", "Ceftriaxone", 42, "CEF-B201", 105),
        ("C", "Ceftriaxone", 32, "CEF-C301", 120),
        ("D", "Ceftriaxone", 28, "CEF-D401", 95),
        ("F", "Ceftriaxone", 26, "CEF-F601", 115),

        # Salbutamol: D critical (8), B surplus (95, 30 expiring in 28d)
        ("D", "Salbutamol", 8, "SAL-D401", 72),
        ("B", "Salbutamol", 30, "SAL-B201-EXP", 28),
        ("B", "Salbutamol", 65, "SAL-B202", 165),
        ("A", "Salbutamol", 52, "SAL-A101", 140),
        ("C", "Salbutamol", 30, "SAL-C301", 98),
        ("E", "Salbutamol", 55, "SAL-E501", 130),
        ("F", "Salbutamol", 19, "SAL-F601", 84),

        # ORS: F low (14), C surplus with expiry risk (140)
        ("F", "ORS", 14, "ORS-F601", 110),
        ("C", "ORS", 55, "ORS-C301-EXP", 26),
        ("C", "ORS", 85, "ORS-C302", 210),
        ("A", "ORS", 95, "ORS-A101", 170),
        ("B", "ORS", 75, "ORS-B201", 145),
        ("D", "ORS", 60, "ORS-D401", 130),
        ("E", "ORS", 82, "ORS-E501", 160),

        # Oxytocin (cold-chain): C critical (6), A surplus (72, 22 near expiry)
        ("C", "Oxytocin", 6, "OXY-C301", 58),
        ("A", "Oxytocin", 22, "OXY-A101-EXP", 21),
        ("A", "Oxytocin", 50, "OXY-A102", 135),
        ("B", "Oxytocin", 25, "OXY-B201", 95),
        ("D", "Oxytocin", 24, "OXY-D401", 80),
        ("E", "Oxytocin", 48, "OXY-E501", 125),
        ("F", "Oxytocin", 16, "OXY-F601", 75),

        # Pantoprazole: D has excess near-expiry batch (60 expiring in 19d)
        ("D", "Pantoprazole", 60, "PAN-D401-EXP", 19),
        ("D", "Pantoprazole", 35, "PAN-D402", 150),
        ("F", "Pantoprazole", 11, "PAN-F601", 92),
    ]

    covered_pairs = {(fac, med) for fac, med, *_ in explicit_batches}
    facilities = get_facilities()["facility_id"].tolist()
    medicines = get_medicines()["medicine"].tolist()

    # Fill remaining (facility, medicine) pairs with realistic multi-batch stock
    for fac in facilities:
        for med in medicines:
            if (fac, med) in covered_pairs:
                continue
            qty_total = int(rng.integers(38, 125))
            q1 = int(qty_total * rng.uniform(0.35, 0.55))
            q2 = qty_total - q1
            exp1 = int(rng.integers(35, 95))
            exp2 = int(rng.integers(120, 260))
            prefix = med[:3].upper()
            explicit_batches.append((fac, med, q1, f"{prefix}-{fac}101", exp1))
            explicit_batches.append((fac, med, q2, f"{prefix}-{fac}102", exp2))

    rows = []
    for fac, med, qty, batch_id, exp_days in explicit_batches:
        rows.append(
            {
                "facility_id": fac,
                "medicine": med,
                "quantity": int(qty),
                "batch_id": batch_id,
                "expiry_date": ref_date + timedelta(days=int(exp_days)),
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values(["facility_id", "medicine", "expiry_date"]).reset_index(drop=True)


def load_all_data() -> dict:
    """Return all simulated datasets in a dictionary."""
    facilities = get_facilities()
    dist_km, time_hrs = get_distance_matrices(facilities)
    medicines = get_medicines()
    history = generate_consumption_history(facilities, medicines)
    batches = generate_inventory_batches()
    return {
        "reference_date": REFERENCE_DATE,
        "facilities": facilities,
        "distance_km": dist_km,
        "transport_hours": time_hrs,
        "medicines": medicines,
        "history": history,
        "batches": batches,
    }
