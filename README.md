# 🩺 MediSync AI — Medicine Supply Intelligence Platform

**Live Demo:** Deploy directly on [Streamlit Community Cloud](https://share.streamlit.io/) (`Main file path: app.py`) — zero API keys or database required.

> **Prevent medicine shortages and expiry wastage BEFORE they happen.**  
> Zero-setup, offline-ready Streamlit demo powered by predictive analytics, FEFO expiry simulation, automated peer-to-peer redistribution, and explainable AI.

---

## 1. Problem Statement

Public and regional healthcare networks (District Hospitals, Community Health Centres, Primary Health Centres, and City Clinics) routinely suffer from a **dual paradox**:
1. **Imminent Stockouts** — One facility runs out of life-saving medicines (e.g., Amoxicillin, Insulin, Oxytocin) days before supplier replenishment arrives.
2. **Simultaneous Expiry Wastage** — A neighboring facility just 10–25 km away holds excess stock of the exact same medicine that expires unused on the shelf.

Manual spreadsheets and reactive ordering fail to spot cross-facility imbalances early, lack batch-level **FEFO (First-Expired, First-Out)** visibility, and incur costly emergency procurement surcharges.

---

## 2. Solution Overview

**MediSync AI** unifies demand forecasting, expiry risk modeling, network redistribution, procurement planning, and explainable AI in a single Command Center:

- **Zero External Dependencies:** Runs 100% on seeded simulated data (`data.py`) across 6 Punjab/Chandigarh healthcare facilities and 12 essential medicines. No database, no backend server, and no API keys required.
- **Built-in Showcase Scenario (A / B / C):** Immediately highlights the classic imbalance on launch:
  - **Medicine X (Amoxicillin):** Facility A = `5`, Facility B = `100` (40 near expiry), Facility C = `20` → A runs out in ~4 days; MediSync automatically proposes transferring B's near-expiry batch to A.
  - **Medicine Y (Metformin):** A = `80`, B = `10`, C = `15` → A redistributes surplus to B & C.
  - **Medicine Z (Azithromycin):** A = `20`, B = `15`, C = `120` (45 near expiry) → C transfers near-expiry stock to B & A.
- **Optional LLM Enhancement:** Automatically uses `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` if set in environment variables, and seamlessly runs an offline rule-based intelligence engine otherwise.

---

## 3. Architecture Diagram

```text
+-------------------------------------------------------------------------+
|                        Streamlit Command Center                         |
|                               (app.py)                                  |
|  [KPI Strip]  [Command Center]  [Tab 1..5]  [Filters & Demo Presets]    |
+----+--------------+---------------+----------------+---------------+----+
     |              |               |                |               |
     v              v               v                v               v
+---------+   +-----------+   +------------+   +-----------+   +----------+
|forecast |   |  expiry   |   |redistrib.  |   |procurement|   | explain  |
|  .py    |   |   .py     |   |   .py      |   |   .py     |   |   .py    |
+----+----+   +-----+-----+   +-----+------+   +-----+-----+   +----+-----+
     |              |               |                |              |
     |  LinearReg   |  FEFO Batch   | Safety Stock   | Z-score ROP  | Template
     |  + EWMA + CI |  Consumption  | + Cold-Chain   | + Budget     | or LLM
     |              |  Simulation   | + Truck Cap    | + CSV Export | Q&A
     +--------------+---------------+----------------+--------------+
                                    ^
                                    |
                          +---------+---------+
                          |      data.py      |
                          | 6 Facilities (GIS)|
                          | 12 Medicines      |
                          | 90d History +     |
                          | Batch Inventory   |
                          +-------------------+
```

---

## 4. How Each Feature Works

### 1️⃣ Predictive Stockout Intelligence (`forecast.py`)
- Combines **scikit-learn `LinearRegression`** (time trend + Monday–Sunday OPD seasonality) with a **14-day EWMA** (`60% / 40%` blend) to stay sensitive to sudden demand spikes.
- Computes 30-day demand projections with **95% confidence bands**, projected stock depletion curves, `days_remaining`, and `predicted_stockout_date`.
- Classifies every `(facility, medicine)` pair into **Critical (`<5d`)**, **High (`<10d`)**, **Medium (`<20d`)**, or **Safe (`≥20d`)**, rendered on an interactive Facility × Medicine risk heatmap.

### 2️⃣ Medicine Expiry Intelligence (`expiry.py`)
- Sorts inventory batches per `(facility, medicine)` in **FEFO** order (`expiry_date` ascending).
- Simulates daily consumption against each batch sequentially to identify **unconsumed units at expiry (`at_risk_units`)** and **Value at Risk (₹)**.
- Filters by **30 / 60 / 90-day** windows and recommends batch-level actions: *Transfer to Deficit Facility*, *Use-First (FEFO Priority)*, *Discount / Return to Supplier*, or *Donate / Rapid Clinical Use*.

### 3️⃣ Smart Resource Redistribution (`redistribution.py`)
- Matches shortage facilities (`days_remaining < lead_time + buffer`) with surplus donors (`stock > lead_time + safety_buffer`).
- **Constraints enforced:**
  1. Prioritizes donor batches with near-expiry `at_risk_units` first (FEFO donor priority).
  2. Never violates donor safety stock.
  3. Enforces **2–8°C cold-chain certification** (e.g., Insulin & Oxytocin cannot be routed to non-cold-chain-certified facilities).
  4. Caps per-trip dispatch at **60 units/truck** and scores matches by urgency, expiry value saved, and road distance.
- Visualizes transfers on an interactive **OpenStreetMap** facility network, provides **Approve / Reject** buttons (labelled *For Authorised Personnel Only*), and exports transfer orders to **CSV**.

### 4️⃣ Intelligent Procurement Planning (`procurement.py`)
- Nets out scheduled/approved transfers first so facilities never double-order stock already moving within the network.
- Computes **Z-score Safety Stock** (`Z = 1.96` High, `1.65` Medium, `1.28` Low criticality) and **Reorder Point** (`Lead-Time Demand + Safety Stock`).
- Generates prioritized purchase orders (`Urgent`, `High`, `Standard`) with `order_by_date`, estimated spend (₹), and **CSV export**.

### 5️⃣ AI Decision Intelligence (`explain.py`)
- **Plain-Language Shortage Explainer:** Explains *WHY* a shortage occurs (trend %, recent spike, lead time), *WHICH* facilities are affected, and *WHAT* transfer/procurement actions reduce risk.
- **What-If Simulator:** Live sliders for **Demand Surge (%)** and **Supplier Delay (days)** immediately recompute risk levels and lead-time breaches across the entire network.
- **Ask MediSync Chat:** Answers natural-language questions over the live computed dataframes (`"Which facility is at highest risk?"`, `"Status of Medicine X"`, `"How much money can we save?"`).

---

## 5. Key Assumptions

- **Simulated Telemetry:** 90 days of daily consumption and batch expiries are deterministically generated with `SEED = 42` for reproducible demos.
- **Road Distance & ETA:** Computed via Haversine distance × `1.25` road-winding factor, assuming `38 km/h` regional medical van speed plus `0.35 h` dispatch overhead.
- **Transport Cost & Savings:** Transport cost estimated at `₹18/km`; emergency procurement surcharge avoided estimated at `25%` of unit cost.
- **Service Levels:** Safety stock targets `97.5%` (High), `95.0%` (Medium), and `90.0%` (Low criticality).

---

## 6. How to Run

### Prerequisites
- Python **3.10+** (tested on Python 3.14)

### Single-Command Launch
```bash
pip install -r requirements.txt && streamlit run app.py
```

*(Optional)* To enable LLM-enhanced narratives in Tab 5:
```bash
# PowerShell
$env:GEMINI_API_KEY="your-key"
# or
$env:ANTHROPIC_API_KEY="your-key"
streamlit run app.py
```

---

## 7. Future Scope

- **Real HMIS / ERP Integration:** Bi-directional HL7 FHIR / REST connectors to state e-Aushadhi, hospital pharmacy ERP, and central warehouse systems.
- **IoT Cold-Chain Telemetry:** Live MQTT/webhook ingestion of 2–8°C refrigerator & transit logger temperatures with automated excursion alerts.
- **Advanced Time-Series Forecasting:** Multi-horizon demand forecasting using **Prophet**, **Temporal Fusion Transformers / LSTM**, and external disease-surveillance signals (dengue, seasonal flu).
- **Blockchain Batch Traceability:** Tamper-evident audit trail for inter-facility transfers, batch provenance, and recall management.
- **Multilingual Frontline UI:** Regional language support (Punjabi, Hindi, English) and WhatsApp/SMS alerts for PHC pharmacists.
