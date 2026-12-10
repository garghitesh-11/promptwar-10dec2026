"""
MediSync AI — AI-Powered Medicine Supply Intelligence Platform.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data import load_all_data
from expiry import compute_expiry_intelligence
from explain import active_llm_provider, answer_medisync_question, explain_shortage
from forecast import build_depletion_curve, compute_stockout_intelligence
from procurement import compute_procurement_plan
from redistribution import generate_redistribution_proposals


st.set_page_config(
    page_title="MediSync AI | Medicine Supply Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Dark Healthcare Theme Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #0f1d32 0%, #090e1a 55%);
        color: #e2e8f0;
    }
    .medisync-header {
        background: linear-gradient(135deg, rgba(20, 184, 166, 0.16), rgba(56, 189, 248, 0.10));
        border: 1px solid rgba(20, 184, 166, 0.35);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    .medisync-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .medisync-sub {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-top: 4px;
    }
    .kpi-card {
        background: rgba(17, 24, 39, 0.88);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.78rem;
        margin-top: 5px;
    }
    .story-step {
        background: rgba(15, 23, 42, 0.92);
        border-left: 3px solid #14b8a6;
        border-radius: 8px;
        padding: 12px 14px;
        height: 100%;
    }
    .story-step h4 {
        margin: 0 0 6px 0;
        font-size: 0.95rem;
        color: #2dd4bf;
    }
    .story-step p {
        margin: 0;
        font-size: 0.84rem;
        color: #cbd5e1;
        line-height: 1.45;
    }
    .alert-item {
        background: rgba(15, 23, 42, 0.85);
        border-radius: 8px;
        padding: 10px 12px;
        margin-bottom: 8px;
        border-left: 4px solid #ef4444;
        font-size: 0.86rem;
    }
    .alert-high { border-left-color: #f97316; }
    .alert-expiry { border-left-color: #eab308; }
    .alert-info { border-left-color: #14b8a6; }
    .auth-badge {
        display: inline-block;
        background: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.4);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Analytics Pipeline
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_base_data():
    return load_all_data()


@st.cache_data(show_spinner=False)
def run_analytics(demand_surge_pct: float, supplier_delay_days: int):
    data = get_base_data()
    stockout_df = compute_stockout_intelligence(
        facilities_df=data["facilities"],
        medicines_df=data["medicines"],
        history_df=data["history"],
        batches_df=data["batches"],
        ref_date=data["reference_date"],
        demand_surge_pct=demand_surge_pct,
        supplier_delay_days=supplier_delay_days,
    )
    expiry_df = compute_expiry_intelligence(
        batches_df=data["batches"],
        stockout_df=stockout_df,
        ref_date=data["reference_date"],
    )
    proposals_df, blocked_df = generate_redistribution_proposals(
        stockout_df=stockout_df,
        expiry_df=expiry_df,
        facilities_df=data["facilities"],
        dist_km_df=data["distance_km"],
        time_hrs_df=data["transport_hours"],
    )
    return stockout_df, expiry_df, proposals_df, blocked_df


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
base_data = get_base_data()
all_fac_ids = base_data["facilities"]["facility_id"].tolist()
all_meds = base_data["medicines"]["medicine"].tolist()

if "approvals" not in st.session_state:
    st.session_state.approvals = {}
if "example_focus" not in st.session_state:
    st.session_state.example_focus = True
if "demand_surge" not in st.session_state:
    st.session_state.demand_surge = 0
if "supplier_delay" not in st.session_state:
    st.session_state.supplier_delay = 0
if "selected_facilities" not in st.session_state:
    st.session_state.selected_facilities = all_fac_ids
if "selected_medicines" not in st.session_state:
    st.session_state.selected_medicines = all_meds
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "text": "Hello! I am **MediSync AI**. Ask me about stockout risks, expiring batches, transfer savings, or specific medicines (e.g., *'Which facility is at highest risk?'* or *'Status of Medicine X'*).",
        }
    ]


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 MediSync AI")
    st.caption("Preventing medicine shortages & expiry waste across Punjab/Chandigarh facilities.")
    st.info(f"**Intelligence:** {active_llm_provider()}", icon="🧠")

    st.markdown("### 🎯 Demo Presets")
    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        if st.button("Example A/B/C", width="stretch", help="Focus on Facilities A, B, C and Medicines X (Amoxicillin), Y (Metformin), Z (Azithromycin)"):
            st.session_state.selected_facilities = ["A", "B", "C"]
            st.session_state.selected_medicines = ["Amoxicillin", "Metformin", "Azithromycin"]
            st.session_state.example_focus = True
            st.rerun()
    with c_btn2:
        if st.button("Reset Demo", width="stretch", help="Restore all 6 facilities, 12 medicines, clear approvals and what-if sliders"):
            st.session_state.selected_facilities = all_fac_ids
            st.session_state.selected_medicines = all_meds
            st.session_state.approvals = {}
            st.session_state.demand_surge = 0
            st.session_state.supplier_delay = 0
            st.session_state.example_focus = True
            st.rerun()

    st.markdown("### 🔍 Network Filters")
    fac_label_map = dict(zip(base_data["facilities"]["facility_id"], base_data["facilities"]["short_name"]))
    selected_facilities = st.multiselect(
        "Facilities",
        options=all_fac_ids,
        default=st.session_state.selected_facilities,
        format_func=lambda fid: fac_label_map.get(fid, fid),
    )
    selected_medicines = st.multiselect(
        "Essential Medicines",
        options=all_meds,
        default=st.session_state.selected_medicines,
    )
    st.session_state.selected_facilities = selected_facilities
    st.session_state.selected_medicines = selected_medicines

    if st.session_state.demand_surge != 0 or st.session_state.supplier_delay != 0:
        st.warning(
            f"What-If Active: Surge {st.session_state.demand_surge:+d}%, Delay +{st.session_state.supplier_delay}d"
        )

    st.markdown("---")
    st.caption(f"Reference Date: **{base_data['reference_date']}** | Seeded Simulation (Offline-Ready)")


# Compute analytics (full network + filtered view)
stockout_full, expiry_full, proposals_full, blocked_full = run_analytics(
    float(st.session_state.demand_surge),
    int(st.session_state.supplier_delay),
)

# Sync approval status into proposals dataframe
if not proposals_full.empty:
    proposals_full = proposals_full.copy()
    proposals_full["status"] = proposals_full["proposal_id"].map(
        lambda pid: st.session_state.approvals.get(pid, "Pending")
    )

procurement_full = compute_procurement_plan(
    stockout_df=stockout_full,
    proposals_df=proposals_full,
    approval_states=st.session_state.approvals,
    ref_date=base_data["reference_date"],
    include_pending_transfers=True,
)

# Apply sidebar filters
stockout_df = stockout_full[
    stockout_full["facility_id"].isin(selected_facilities)
    & stockout_full["medicine"].isin(selected_medicines)
].copy()

expiry_df = expiry_full[
    expiry_full["facility_id"].isin(selected_facilities)
    & expiry_full["medicine"].isin(selected_medicines)
].copy()

if not proposals_full.empty:
    proposals_df = proposals_full[
        (
            proposals_full["from_facility"].isin(selected_facilities)
            | proposals_full["to_facility"].isin(selected_facilities)
        )
        & proposals_full["medicine"].isin(selected_medicines)
    ].copy()
else:
    proposals_df = proposals_full.copy()

if not procurement_full.empty:
    procurement_df = procurement_full[
        procurement_full["facility_id"].isin(selected_facilities)
        & procurement_full["medicine"].isin(selected_medicines)
    ].copy()
else:
    procurement_df = procurement_full.copy()


# ---------------------------------------------------------------------------
# Top Header & KPI Strip
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="medisync-header">
        <div class="medisync-title">🩺 MediSync AI — Supply Chain Command Center</div>
        <div class="medisync-sub">
            Predictive Shortage Intelligence · FEFO Expiry Prevention · Automated Redistribution · Explainable AI
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

critical_count = int((stockout_df["risk_level"] == "Critical").sum())
high_count = int((stockout_df["risk_level"] == "High").sum())
active_props = proposals_df[proposals_df["status"] != "Rejected"] if not proposals_df.empty else proposals_df
units_saved = int(active_props["expiry_waste_avoided_units"].sum()) if not active_props.empty else 0
rs_saved = float(active_props["cost_saved_rs"].sum()) if not active_props.empty else 0.0
stockouts_prevented = (
    int(active_props[["to_facility", "medicine"]].drop_duplicates().shape[0])
    if not active_props.empty
    else 0
)
pending_count = int((proposals_df["status"] == "Pending").sum()) if not proposals_df.empty else 0
approved_count = int((proposals_df["status"] == "Approved").sum()) if not proposals_df.empty else 0

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Critical Stockout Risk (&lt;5d)</div>
            <div class="kpi-value" style="color:#f87171;">{critical_count}</div>
            <div class="kpi-delta" style="color:#fb923c;">+{high_count} High Risk (&lt;10d)</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Units Saved From Expiry</div>
            <div class="kpi-value" style="color:#2dd4bf;">{units_saved:,}</div>
            <div class="kpi-delta" style="color:#94a3b8;">FEFO donor matching</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Projected Savings (₹)</div>
            <div class="kpi-value" style="color:#38bdf8;">₹{rs_saved:,.0f}</div>
            <div class="kpi-delta" style="color:#94a3b8;">Waste + emergency cost avoided</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Stockouts Prevented</div>
            <div class="kpi-value" style="color:#4ade80;">{stockouts_prevented}</div>
            <div class="kpi-delta" style="color:#94a3b8;">Facility-medicine pairs stabilized</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Transfers Pending</div>
            <div class="kpi-value" style="color:#fbbf24;">{pending_count}</div>
            <div class="kpi-delta" style="color:#4ade80;">{approved_count} Approved</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.write("")

# ---------------------------------------------------------------------------
# Navigation Tabs (Command Center Home + 5 Core Features)
# ---------------------------------------------------------------------------
tab_home, tab_stockout, tab_expiry, tab_redist, tab_procure, tab_ai = st.tabs(
    [
        "🏠 Command Center",
        "1️⃣ Predictive Stockout",
        "2️⃣ Expiry Intelligence",
        "3️⃣ Smart Redistribution",
        "4️⃣ Procurement Planning",
        "5️⃣ AI Decision Intelligence",
    ]
)


def _risk_heatmap_figure(df: pd.DataFrame, title: str = "Network Stockout Risk Matrix (Days Remaining)") -> go.Figure:
    """Build an explainable risk heatmap colored by Critical/High/Medium/Safe."""
    pivot_days = df.pivot(index="short_name", columns="medicine", values="days_remaining")
    pivot_risk = df.pivot(index="short_name", columns="medicine", values="risk_rank")
    pivot_stock = df.pivot(index="short_name", columns="medicine", values="current_stock")
    pivot_dem = df.pivot(index="short_name", columns="medicine", values="forecast_daily_demand")

    # Map risk_rank 0..3 -> discrete colorscale
    colorscale = [
        [0.0, "#dc2626"],   # 0: Critical
        [0.24, "#dc2626"],
        [0.25, "#ea580c"],  # 1: High
        [0.49, "#ea580c"],
        [0.50, "#ca8a04"],  # 2: Medium
        [0.74, "#ca8a04"],
        [0.75, "#0d9488"],  # 3: Safe
        [1.0, "#0d9488"],
    ]

    text_vals = []
    hover_vals = []
    for fac in pivot_days.index:
        t_row, h_row = [], []
        for med in pivot_days.columns:
            d = pivot_days.loc[fac, med]
            s = pivot_stock.loc[fac, med]
            dm = pivot_dem.loc[fac, med]
            if pd.isna(d):
                t_row.append("-")
                h_row.append("No data")
            else:
                label = f"{d:.1f}d" if d < 99 else "99+d"
                t_row.append(label)
                h_row.append(
                    f"<b>{fac}</b><br>Medicine: {med}<br>Stock: {int(s)} units<br>"
                    f"Forecast Demand: {dm:.2f}/day<br>Days Remaining: {d:.1f}d"
                )
        text_vals.append(t_row)
        hover_vals.append(h_row)

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot_risk.values,
            x=list(pivot_days.columns),
            y=list(pivot_days.index),
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 11, "color": "white"},
            hovertext=hover_vals,
            hoverinfo="text",
            colorscale=colorscale,
            zmin=0,
            zmax=3,
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=340,
        margin=dict(l=10, r=10, t=42, b=10),
        xaxis=dict(tickangle=-25),
    )
    return fig


# ===========================================================================
# TAB 0: COMMAND CENTER (HOME PAGE)
# ===========================================================================
with tab_home:
    # Example Scenario A/B/C Spotlight (Visible immediately on first launch!)
    with st.container(border=True):
        h_col1, h_col2 = st.columns([3, 1])
        with h_col1:
            st.subheader("🎯 Featured Demo Scenario: Facilities A, B, C (Medicines X, Y, Z)")
            st.caption(
                "Exact showcase matrix: **Medicine X (Amoxicillin)** `[A=5, B=100, C=20]` · "
                "**Medicine Y (Metformin)** `[A=80, B=10, C=15]` · "
                "**Medicine Z (Azithromycin)** `[A=20, B=15, C=120]`"
            )
        with h_col2:
            if st.button("Filter View to A / B / C", width="stretch"):
                st.session_state.selected_facilities = ["A", "B", "C"]
                st.session_state.selected_medicines = ["Amoxicillin", "Metformin", "Azithromycin"]
                st.rerun()

        # Pull live stats for A/B/C scenario
        abc_stock = stockout_full[
            stockout_full["facility_id"].isin(["A", "B", "C"])
            & stockout_full["medicine"].isin(["Amoxicillin", "Metformin", "Azithromycin"])
        ]
        a_amx = abc_stock[(abc_stock["facility_id"] == "A") & (abc_stock["medicine"] == "Amoxicillin")].iloc[0]
        b_amx_exp = expiry_full[expiry_full["batch_id"] == "AMX-B201-EXP"].iloc[0]
        abc_props = (
            proposals_full[
                proposals_full["from_facility"].isin(["A", "B", "C"])
                & proposals_full["to_facility"].isin(["A", "B", "C"])
                & proposals_full["medicine"].isin(["Amoxicillin", "Metformin", "Azithromycin"])
            ]
            if not proposals_full.empty
            else pd.DataFrame()
        )

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(
                f"""<div class="story-step">
                    <h4>1. Detect Imbalance</h4>
                    <p><b>Facility A</b> holds only <b>{int(a_amx['current_stock'])} units</b> of Medicine X (Amoxicillin), while <b>Facility B</b> sits on <b>100 units</b> (40 expiring in {int(b_amx_exp['days_to_expiry'])}d). Meanwhile B &amp; C are low on Y &amp; Z.</p>
                </div>""",
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                f"""<div class="story-step" style="border-left-color:#38bdf8;">
                    <h4>2. Forecast Depletion</h4>
                    <p>EWMA + Regression forecasts <b>{a_amx['forecast_daily_demand']:.2f}/day</b> demand at A (trend {a_amx['trend_pct']:+.1f}%). Facility A runs out of X in <b>~{a_amx['days_remaining']:.1f} days</b> — before the {int(a_amx['effective_lead_time'])}d supplier lead time.</p>
                </div>""",
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                f"""<div class="story-step" style="border-left-color:#eab308;">
                    <h4>3. FEFO Smart Match</h4>
                    <p>Optimizer protects donor safety stock, checks distance (14 km B→A), and selects B's near-expiry batch <b>AMX-B201-EXP</b> plus surplus Y from A and Z from C.</p>
                </div>""",
                unsafe_allow_html=True,
            )
        with s4:
            abc_saved = float(abc_props["cost_saved_rs"].sum()) if not abc_props.empty else 0.0
            abc_trf_n = len(abc_props)
            st.markdown(
                f"""<div class="story-step" style="border-left-color:#4ade80;">
                    <h4>4. Propose Transfers</h4>
                    <p><b>{abc_trf_n} automated transfers</b> generated across A/B/C, preventing stockouts at A, B &amp; C while rescuing near-expiry stock (<b>₹{abc_saved:,.0f} saved</b>).</p>
                </div>""",
                unsafe_allow_html=True,
            )

        if not abc_props.empty:
            st.markdown("**A/B/C Scenario Matrix & Recommended Transfers:**")
            m_col1, m_col2 = st.columns([1.1, 1.9])
            with m_col1:
                abc_pivot = abc_stock.pivot(index="facility_id", columns="medicine", values="current_stock")[
                    ["Amoxicillin", "Metformin", "Azithromycin"]
                ]
                abc_pivot.columns = ["Med X (Amoxicillin)", "Med Y (Metformin)", "Med Z (Azithromycin)"]
                abc_pivot.index = [f"Facility {i}" for i in abc_pivot.index]
                st.dataframe(abc_pivot, width="stretch")
            with m_col2:
                st.dataframe(
                    abc_props[
                        [
                            "proposal_id",
                            "from_facility",
                            "to_facility",
                            "medicine",
                            "quantity",
                            "batch_id",
                            "stockout_days_avoided",
                            "expiry_waste_avoided_units",
                            "cost_saved_rs",
                            "status",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

    st.write("")

    # Headline Risk Heatmap & Live Alert Feed
    c_left, c_right = st.columns([1.65, 1.0])
    with c_left:
        if stockout_df.empty:
            st.info("Select at least one facility and medicine in the sidebar to view the heatmap.")
        else:
            st.plotly_chart(_risk_heatmap_figure(stockout_df), width="stretch")
            st.caption("Legend: Red = Critical (<5d) · Orange = High (<10d) · Amber = Medium (<20d) · Teal = Safe (≥20d)")

    with c_right:
        st.markdown("### 🚨 Live Supply Alert Feed")
        alerts_shown = 0
        for _, r in stockout_df[stockout_df["risk_level"].isin(["Critical", "High"])].head(4).iterrows():
            cls = "alert-item" if r["risk_level"] == "Critical" else "alert-item alert-high"
            st.markdown(
                f"""<div class="{cls}">
                    <b>{r['risk_level'].upper()} STOCKOUT:</b> {r['medicine']} at <b>{r['short_name']}</b> —
                    <b>{r['days_remaining']:.1f} days</b> left ({int(r['current_stock'])} units).
                </div>""",
                unsafe_allow_html=True,
            )
            alerts_shown += 1

        for _, e in expiry_df[expiry_df["at_risk_units"] > 0].head(3).iterrows():
            st.markdown(
                f"""<div class="alert-item alert-expiry">
                    <b>EXPIRY RISK:</b> Batch <code>{e['batch_id']}</code> ({e['medicine']} at {e['short_name']}) —
                    <b>{int(e['at_risk_units'])} units</b> (₹{e['value_at_risk_rs']:,.0f}) expire in {int(e['days_to_expiry'])}d.
                </div>""",
                unsafe_allow_html=True,
            )
            alerts_shown += 1

        if alerts_shown == 0:
            st.markdown(
                """<div class="alert-item alert-info">
                    <b>ALL CLEAR:</b> No critical shortages or expiry waste alerts in current filter.
                </div>""",
                unsafe_allow_html=True,
            )

    # Impact Summary: Before vs After MediSync AI
    st.markdown("### 📊 Network Impact Summary: Before vs. After MediSync AI")
    total_exp_risk_rs = float(expiry_df["value_at_risk_rs"].sum())
    rescued_exp_rs = float(active_props["expiry_value_saved_rs"].sum()) if not active_props.empty else 0.0
    after_exp_rs = max(0.0, total_exp_risk_rs - rescued_exp_rs)

    at_risk_pairs_before = int(stockout_df["risk_level"].isin(["Critical", "High"]).sum())
    covered_pairs = (
        set(zip(active_props["to_facility"], active_props["medicine"]))
        if not active_props.empty
        else set()
    )
    at_risk_pairs_after = sum(
        1
        for _, r in stockout_df[stockout_df["risk_level"].isin(["Critical", "High"])].iterrows()
        if (r["facility_id"], r["medicine"]) not in covered_pairs
    )

    emerg_cost_before = round(
        sum(
            max(0, r["effective_lead_time"] * r["forecast_daily_demand"] - r["current_stock"]) * r["unit_cost"] * 1.25
            for _, r in stockout_df[stockout_df["risk_level"].isin(["Critical", "High"])].iterrows()
        ),
        0,
    )
    emerg_cost_after = round(
        max(0.0, emerg_cost_before - (rs_saved - rescued_exp_rs)),
        0,
    )

    imp_c1, imp_c2 = st.columns([1.3, 1.0])
    with imp_c1:
        comp_df = pd.DataFrame(
            {
                "Metric": ["Expiry Wastage (₹)", "Expiry Wastage (₹)", "Emergency Cost (₹)", "Emergency Cost (₹)"],
                "State": ["Before MediSync", "After MediSync", "Before MediSync", "After MediSync"],
                "Amount (₹)": [total_exp_risk_rs, after_exp_rs, emerg_cost_before, emerg_cost_after],
            }
        )
        fig_imp = px.bar(
            comp_df,
            x="Metric",
            y="Amount (₹)",
            color="State",
            barmode="group",
            color_discrete_map={"Before MediSync": "#ef4444", "After MediSync": "#14b8a6"},
            title="Financial Wastage & Emergency Procurement Exposure",
        )
        fig_imp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            height=270,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_imp, width="stretch")

    with imp_c2:
        st.markdown(
            f"""
            - **Shortages Prevented:** Reduced Critical/High facility-medicine alerts from **{at_risk_pairs_before}** down to **{at_risk_pairs_after}** through peer-to-peer stock balancing.
            - **Expiry Wastage Reduced:** Cut projected expiry loss from **₹{total_exp_risk_rs:,.0f}** to **₹{after_exp_rs:,.0f}** (**{((rescued_exp_rs / total_exp_risk_rs) * 100) if total_exp_risk_rs > 0 else 0:.1f}% reduction**).
            - **Total Net Savings:** **₹{rs_saved:,.0f}** saved across rescued near-expiry stock and avoided emergency surcharges (net of transport cost).
            """
        )


# ===========================================================================
# TAB 1: PREDICTIVE STOCKOUT INTELLIGENCE
# ===========================================================================
with tab_stockout:
    st.subheader("1️⃣ Predictive Stockout Intelligence")
    st.caption(
        "Forecasts 30-day daily consumption using scikit-learn LinearRegression (trend + weekday seasonality) blended with 14-day EWMA, plus 95% confidence bands.",
        help="Explainable AI: Model weights 60% regression (trend + Mon-Sun OPD pattern) and 40% recent 14-day EWMA to catch sudden demand surges immediately.",
    )

    if stockout_df.empty:
        st.info("No data available for current filter selection.")
    else:
        st.plotly_chart(_risk_heatmap_figure(stockout_df, "Facility × Medicine Stockout Risk Heatmap"), width="stretch")

        st.markdown("#### 📋 Sortable Inventory Risk Table")
        disp_cols = [
            "short_name",
            "medicine",
            "criticality",
            "cold_chain",
            "current_stock",
            "forecast_daily_demand",
            "trend_pct",
            "days_remaining",
            "predicted_stockout_date",
            "effective_lead_time",
            "risk_level",
        ]
        st.dataframe(
            stockout_df[disp_cols].rename(
                columns={
                    "short_name": "Facility",
                    "medicine": "Medicine",
                    "criticality": "Criticality",
                    "cold_chain": "Cold Chain",
                    "current_stock": "Stock",
                    "forecast_daily_demand": "Forecast/Day",
                    "trend_pct": "Trend %",
                    "days_remaining": "Days Left",
                    "predicted_stockout_date": "Stockout Date",
                    "effective_lead_time": "Lead Time (d)",
                    "risk_level": "Risk",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### 📈 Stock Depletion Trajectory & 95% Confidence Band")
        sel_col1, sel_col2 = st.columns(2)
        with sel_col1:
            pair_fac = st.selectbox(
                "Select Facility",
                options=stockout_df["facility_id"].unique().tolist(),
                format_func=lambda fid: fac_label_map.get(fid, fid),
                key="depletion_fac",
            )
        with sel_col2:
            avail_meds_for_fac = stockout_df[stockout_df["facility_id"] == pair_fac]["medicine"].tolist()
            pair_med = st.selectbox("Select Medicine", options=avail_meds_for_fac, key="depletion_med")

        sel_row = stockout_df[
            (stockout_df["facility_id"] == pair_fac) & (stockout_df["medicine"] == pair_med)
        ].iloc[0]
        pair_hist = base_data["history"][
            (base_data["history"]["facility_id"] == pair_fac)
            & (base_data["history"]["medicine"] == pair_med)
        ]
        hist_sorted, fc_curve = build_depletion_curve(
            pair_hist,
            current_stock=int(sel_row["current_stock"]),
            horizon_days=30,
            demand_surge_pct=float(st.session_state.demand_surge),
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_dem = go.Figure()
            fig_dem.add_trace(
                go.Scatter(
                    x=hist_sorted["date"],
                    y=hist_sorted["consumed_units"],
                    mode="lines",
                    name="Historical Daily Consumption (90d)",
                    line=dict(color="#64748b", width=1.6),
                )
            )
            fig_dem.add_trace(
                go.Scatter(
                    x=fc_curve["date"],
                    y=fc_curve["ci_upper"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_dem.add_trace(
                go.Scatter(
                    x=fc_curve["date"],
                    y=fc_curve["ci_lower"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(56, 189, 248, 0.22)",
                    name="95% Confidence Band",
                )
            )
            fig_dem.add_trace(
                go.Scatter(
                    x=fc_curve["date"],
                    y=fc_curve["forecast_daily"],
                    mode="lines",
                    name="Forecasted Daily Demand",
                    line=dict(color="#38bdf8", width=2.4),
                )
            )
            fig_dem.update_layout(
                title=f"Daily Demand Forecast — {pair_med} ({fac_label_map[pair_fac]})",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
                height=320,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_dem, width="stretch")

        with ch2:
            fig_dep = go.Figure()
            fig_dep.add_trace(
                go.Scatter(
                    x=fc_curve["date"],
                    y=fc_curve["stock_optimistic"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_dep.add_trace(
                go.Scatter(
                    x=fc_curve["date"],
                    y=fc_curve["stock_pessimistic"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(20, 184, 166, 0.22)",
                    name="Depletion Confidence Range",
                )
            )
            fig_dep.add_trace(
                go.Scatter(
                    x=fc_curve["date"],
                    y=fc_curve["projected_stock"],
                    mode="lines+markers",
                    name="Projected Stock Remaining",
                    line=dict(color="#14b8a6", width=2.5),
                    marker=dict(size=4),
                )
            )
            fig_dep.add_hline(y=0, line_dash="dash", line_color="#ef4444", annotation_text="Stockout (0 units)")
            fig_dep.update_layout(
                title=f"Projected Stock Depletion ({int(sel_row['current_stock'])} units → {sel_row['days_remaining']:.1f}d left)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
                height=320,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_dep, width="stretch")


# ===========================================================================
# TAB 2: MEDICINE EXPIRY INTELLIGENCE (FEFO)
# ===========================================================================
with tab_expiry:
    st.subheader("2️⃣ Medicine Expiry Intelligence (FEFO Logic)")
    st.caption(
        "Simulates First-Expired-First-Out consumption per batch to flag unconsumed units before expiry and recommend optimal salvage actions.",
        help="Explainable AI: Batches are sorted earliest-expiry first. Earlier batches absorb forecast daily demand first; any leftover units when a batch reaches its expiry date are counted as At-Risk Units.",
    )

    if expiry_df.empty:
        st.info("No batches match current filters.")
    else:
        horizon_filter = st.radio(
            "Expiry Window Filter",
            options=["All Batches", "Expiring ≤ 30 Days", "Expiring ≤ 60 Days", "Expiring ≤ 90 Days"],
            horizontal=True,
        )
        exp_view = expiry_df.copy()
        if horizon_filter == "Expiring ≤ 30 Days":
            exp_view = exp_view[exp_view["days_to_expiry"] <= 30]
        elif horizon_filter == "Expiring ≤ 60 Days":
            exp_view = exp_view[exp_view["days_to_expiry"] <= 60]
        elif horizon_filter == "Expiring ≤ 90 Days":
            exp_view = exp_view[exp_view["days_to_expiry"] <= 90]

        e1, e2, e3 = st.columns(3)
        e1.metric("At-Risk Units (Filtered)", f"{int(exp_view['at_risk_units'].sum()):,}")
        e2.metric("Value at Risk (₹)", f"₹{exp_view['value_at_risk_rs'].sum():,.0f}")
        e3.metric("Batches Flagged", f"{int((exp_view['at_risk_units'] > 0).sum())}")

        at_risk_only = exp_view[exp_view["at_risk_units"] > 0]
        if not at_risk_only.empty:
            fig_exp = px.bar(
                at_risk_only,
                x="medicine",
                y="value_at_risk_rs",
                color="short_name",
                text="at_risk_units",
                title="Projected Expiry Wastage Value (₹) by Medicine & Facility",
                labels={"value_at_risk_rs": "Value at Risk (₹)", "short_name": "Facility"},
            )
            fig_exp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
                height=320,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_exp, width="stretch")
        else:
            st.success("No unconsumed expiry wastage projected within the selected window.")

        st.markdown("#### 📦 Batch-Level FEFO Exposure & Recommended Actions")
        st.dataframe(
            exp_view[
                [
                    "batch_id",
                    "short_name",
                    "medicine",
                    "quantity",
                    "expiry_date",
                    "days_to_expiry",
                    "forecast_daily_demand",
                    "expected_consumed",
                    "at_risk_units",
                    "value_at_risk_rs",
                    "recommended_action",
                ]
            ].rename(
                columns={
                    "batch_id": "Batch ID",
                    "short_name": "Facility",
                    "medicine": "Medicine",
                    "quantity": "Batch Qty",
                    "expiry_date": "Expiry Date",
                    "days_to_expiry": "Days Left",
                    "forecast_daily_demand": "Demand/Day",
                    "expected_consumed": "Est. Consumed",
                    "at_risk_units": "At-Risk Units",
                    "value_at_risk_rs": "Value at Risk (₹)",
                    "recommended_action": "Recommended Action",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# ===========================================================================
# TAB 3: SMART RESOURCE REDISTRIBUTION
# ===========================================================================
with tab_redist:
    st.subheader("3️⃣ Smart Resource Redistribution & Transfer Routing")
    st.markdown(
        '<span class="auth-badge">For Authorised Personnel Only</span> &nbsp; '
        'Prioritizes near-expiry donor batches while enforcing donor safety stock, cold-chain certification, and truck capacity caps (60 units/trip).',
        unsafe_allow_html=True,
    )
    st.write("")

    if proposals_df.empty:
        st.info("No redistribution transfers needed or eligible under current filters.")
    else:
        # Interactive Map (Punjab / Chandigarh Facilities + Transfer Arcs)
        fac_df = base_data["facilities"]
        fac_coords = fac_df.set_index("facility_id")[["lat", "lon", "short_name", "facility_type"]].to_dict("index")

        fig_map = go.Figure()
        use_scattermap = hasattr(go, "Scattermap")

        # Draw transfer lines
        for _, p in proposals_df.iterrows():
            f_id, t_id = p["from_facility"], p["to_facility"]
            if f_id not in fac_coords or t_id not in fac_coords:
                continue
            lat_seq = [fac_coords[f_id]["lat"], fac_coords[t_id]["lat"]]
            lon_seq = [fac_coords[f_id]["lon"], fac_coords[t_id]["lon"]]
            line_color = "#22c55e" if p["status"] == "Approved" else ("#64748b" if p["status"] == "Rejected" else "#38bdf8")

            trace_cls = go.Scattermap if use_scattermap else go.Scattermapbox
            fig_map.add_trace(
                trace_cls(
                    lat=lat_seq,
                    lon=lon_seq,
                    mode="lines",
                    line=dict(width=3, color=line_color),
                    name=f"{p['proposal_id']}: {f_id}→{t_id} ({p['medicine']})",
                    hoverinfo="text",
                    text=f"{p['proposal_id']}: {f_id} → {t_id} | {p['medicine']} ({p['quantity']} units, {p['distance_km']} km)",
                )
            )

        # Draw facility markers
        trace_cls = go.Scattermap if use_scattermap else go.Scattermapbox
        fig_map.add_trace(
            trace_cls(
                lat=fac_df["lat"],
                lon=fac_df["lon"],
                mode="markers+text",
                marker=dict(size=14, color="#14b8a6"),
                text=fac_df["short_name"],
                textposition="top right",
                name="Healthcare Facilities",
                hovertext=[
                    f"<b>{r['name']}</b><br>Type: {r['facility_type']}<br>Region: {r['region']}<br>"
                    f"Cold-Chain: {'Yes' if r['cold_chain_capable'] else 'No'}"
                    for _, r in fac_df.iterrows()
                ],
                hoverinfo="text",
            )
        )

        center_lat = float(fac_df["lat"].mean())
        center_lon = float(fac_df["lon"].mean())
        map_layout = dict(
            style="open-street-map",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=9.5,
        )
        layout_kwargs = dict(
            title="Punjab / Chandigarh Facility Redistribution Network",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            height=390,
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=False,
        )
        if use_scattermap:
            layout_kwargs["map"] = map_layout
        else:
            layout_kwargs["mapbox"] = map_layout
        fig_map.update_layout(**layout_kwargs)
        st.plotly_chart(fig_map, width="stretch")

        # Approval Workflow
        st.markdown("#### ✅ Transfer Proposals & Approval Workflow (For Authorised Personnel)")
        b_col1, b_col2, b_col3 = st.columns([1, 1, 2])
        with b_col1:
            if st.button("Approve All Visible", width="stretch"):
                for pid in proposals_df["proposal_id"]:
                    st.session_state.approvals[pid] = "Approved"
                st.rerun()
        with b_col2:
            csv_bytes = proposals_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export Transfer Order (CSV)",
                data=csv_bytes,
                file_name="medisync_transfer_orders.csv",
                mime="text/csv",
                width="stretch",
            )

        for _, p in proposals_df.iterrows():
            pid = p["proposal_id"]
            status = p["status"]
            status_color = "#4ade80" if status == "Approved" else ("#f87171" if status == "Rejected" else "#fbbf24")
            cc_tag = "❄️ Cold-Chain" if p["cold_chain"] else "Ambient"
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([2.6, 1.5, 1.3, 1.1])
                with c1:
                    st.markdown(
                        f"**{pid}** · `{p['medicine']}` ({p['criticality']}, {cc_tag})  \n"
                        f"**{p['from_name']}** → **{p['to_name']}** | Qty: **{int(p['quantity'])} units** (Batch `{p['batch_id']}`)"
                    )
                    st.caption(f"Rationale: {p['rationale']}")
                with c2:
                    st.markdown(
                        f"Distance: **{p['distance_km']} km** (ETA **{p['eta_hours']}h**)  \n"
                        f"Score: **{p['score']}/100**"
                    )
                with c3:
                    st.markdown(
                        f"Stockout Avoided: **+{p['stockout_days_avoided']}d**  \n"
                        f"Expiry Saved: **{int(p['expiry_waste_avoided_units'])}u** · Net Saved: **₹{p['cost_saved_rs']:,.0f}**"
                    )
                with c4:
                    st.markdown(f"Status: <b style='color:{status_color};'>{status}</b>", unsafe_allow_html=True)
                    ac1, ac2 = st.columns(2)
                    with ac1:
                        if st.button("Approve", key=f"app_{pid}", width="stretch"):
                            st.session_state.approvals[pid] = "Approved"
                            st.rerun()
                    with ac2:
                        if st.button("Reject", key=f"rej_{pid}", width="stretch"):
                            st.session_state.approvals[pid] = "Rejected"
                            st.rerun()

    if not blocked_full.empty:
        with st.expander("🛡️ Safety & Cold-Chain Constraints Enforced (Blocked Routes)"):
            st.dataframe(blocked_full, width="stretch", hide_index=True)


# ===========================================================================
# TAB 4: INTELLIGENT PROCUREMENT PLANNING
# ===========================================================================
with tab_procure:
    st.subheader("4️⃣ Intelligent Procurement Planning (Post-Redistribution Gaps)")
    st.caption(
        "Calculates net stock after active transfers, 7-day review buffer + z-score safety stock (97.5% High / 95% Medium / 90% Low service level), reorder points, and optimal purchase orders.",
        help="Explainable AI: Reorder Point = ((Lead Time + 7d Review) × Daily Demand) + Z × σ_demand × √(Lead Time). Transfers are netted first so you never over-order stock already available in the network.",
    )

    if procurement_df.empty:
        st.success("All filtered facilities meet their reorder points after scheduled redistribution!")
    else:
        p1, p2, p3, p4 = st.columns(4)
        total_budget = float(procurement_df["estimated_cost_rs"].sum())
        urgent_lines = int((procurement_df["priority"] == "Urgent").sum())
        total_units_ord = int(procurement_df["recommended_order_qty"].sum())
        p1.metric("Total Order Budget (₹)", f"₹{total_budget:,.0f}")
        p2.metric("Purchase Lines Needed", f"{len(procurement_df)}")
        p3.metric("Urgent Orders", f"{urgent_lines}")
        p4.metric("Total Units to Procure", f"{total_units_ord:,}")

        c_chart, c_exp = st.columns([1.4, 1.0])
        with c_chart:
            fig_po = px.bar(
                procurement_df,
                x="facility_name",
                y="estimated_cost_rs",
                color="priority",
                color_discrete_map={"Urgent": "#ef4444", "High": "#f97316", "Standard": "#14b8a6"},
                title="Estimated Procurement Spend by Facility & Priority (₹)",
                labels={"estimated_cost_rs": "Estimated Cost (₹)", "facility_name": "Facility"},
            )
            fig_po.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
                height=300,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_po, width="stretch")
        with c_exp:
            st.markdown("#### Budget Breakdown by Criticality")
            crit_sum = (
                procurement_df.groupby("criticality", as_index=False)[["recommended_order_qty", "estimated_cost_rs"]]
                .sum()
                .rename(columns={"criticality": "Criticality", "recommended_order_qty": "Order Qty", "estimated_cost_rs": "Cost (₹)"})
            )
            st.dataframe(crit_sum, width="stretch", hide_index=True)
            st.download_button(
                "📥 Export Purchase Orders (CSV)",
                data=procurement_df.to_csv(index=False).encode("utf-8"),
                file_name="medisync_procurement_plan.csv",
                mime="text/csv",
                width="stretch",
            )

        st.markdown("#### 🧾 Recommended Purchase Orders")
        st.dataframe(
            procurement_df[
                [
                    "priority",
                    "facility_name",
                    "medicine",
                    "criticality",
                    "current_stock",
                    "net_transfer_delta",
                    "post_transfer_stock",
                    "reorder_point",
                    "recommended_order_qty",
                    "order_by_date",
                    "estimated_cost_rs",
                ]
            ].rename(
                columns={
                    "priority": "Priority",
                    "facility_name": "Facility",
                    "medicine": "Medicine",
                    "criticality": "Criticality",
                    "current_stock": "Current",
                    "net_transfer_delta": "Transfer Δ",
                    "post_transfer_stock": "Post-Transfer",
                    "reorder_point": "Reorder Pt",
                    "recommended_order_qty": "Order Qty",
                    "order_by_date": "Order By",
                    "estimated_cost_rs": "Est. Cost (₹)",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# ===========================================================================
# TAB 5: AI DECISION INTELLIGENCE & WHAT-IF SIMULATOR
# ===========================================================================
with tab_ai:
    st.subheader("5️⃣ AI Decision Intelligence, What-If Simulator & Ask MediSync")

    ai_col1, ai_col2 = st.columns([1.25, 1.0])

    with ai_col1:
        st.markdown("#### 🔍 Plain-Language Shortage Explainer")
        if stockout_df.empty:
            st.info("Select facilities and medicines in the sidebar to inspect shortage explanations.")
        else:
            options_df = stockout_df.sort_values(["risk_rank", "days_remaining"])
            option_labels = [
                f"{r['short_name']} — {r['medicine']} ({r['risk_level']}, {r['days_remaining']:.1f}d left)"
                for _, r in options_df.iterrows()
            ]
            chosen_idx = st.selectbox(
                "Select any facility-medicine risk to explain:",
                options=range(len(option_labels)),
                format_func=lambda i: option_labels[i],
            )
            chosen_row = options_df.iloc[chosen_idx]
            explanation_md = explain_shortage(
                row=chosen_row,
                stockout_df=stockout_full,
                proposals_df=proposals_full,
                procurement_df=procurement_full,
            )
            with st.container(border=True):
                st.markdown(explanation_md)

        st.markdown("#### 🎛️ Live What-If Stress Simulator")
        w1, w2 = st.columns(2)
        with w1:
            new_surge = st.slider(
                "Demand Surge (%)",
                min_value=-20,
                max_value=100,
                value=int(st.session_state.demand_surge),
                step=5,
                help="Simulates an epidemic/seasonal OPD surge across all facilities.",
            )
        with w2:
            new_delay = st.slider(
                "Supplier Lead-Time Delay (days)",
                min_value=0,
                max_value=14,
                value=int(st.session_state.supplier_delay),
                step=1,
                help="Simulates transport disruption or manufacturer backlog.",
            )

        if new_surge != st.session_state.demand_surge or new_delay != st.session_state.supplier_delay:
            st.session_state.demand_surge = new_surge
            st.session_state.supplier_delay = new_delay
            st.rerun()

        # Compare baseline (0,0) vs current What-If
        base_stockout, _, _, _ = run_analytics(0.0, 0)
        base_crit = int((base_stockout["risk_level"] == "Critical").sum())
        base_high = int((base_stockout["risk_level"] == "High").sum())
        sim_crit = int((stockout_full["risk_level"] == "Critical").sum())
        sim_high = int((stockout_full["risk_level"] == "High").sum())

        sm1, sm2, sm3 = st.columns(3)
        sm1.metric("Critical Risks (<5d)", sim_crit, delta=sim_crit - base_crit, delta_color="inverse")
        sm2.metric("High Risks (<10d)", sim_high, delta=sim_high - base_high, delta_color="inverse")
        sm3.metric(
            "Lead-Time Breaches",
            int(stockout_full["stockout_before_restock"].sum()),
            delta=int(stockout_full["stockout_before_restock"].sum()) - int(base_stockout["stockout_before_restock"].sum()),
            delta_color="inverse",
        )

    with ai_col2:
        st.markdown("#### 💬 Ask MediSync AI")
        st.caption("Query live supply-chain tables in plain English (offline-capable).")

        # Quick suggestion pills
        q_cols = st.columns(3)
        quick_qs = [
            "Which facility is at highest risk?",
            "Status of Medicine X",
            "How much money can we save?",
        ]
        for idx, qq in enumerate(quick_qs):
            if q_cols[idx].button(qq, key=f"qq_{idx}", width="stretch"):
                ans = answer_medisync_question(qq, stockout_full, expiry_full, proposals_full, procurement_full)
                st.session_state.chat_history.append({"role": "user", "text": qq})
                st.session_state.chat_history.append({"role": "assistant", "text": ans})
                st.rerun()

        chat_box = st.container(height=360, border=True)
        with chat_box:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["text"])

        user_q = st.chat_input("Ask MediSync (e.g. 'Which batches are expiring soon?')")
        if user_q:
            ans = answer_medisync_question(user_q, stockout_full, expiry_full, proposals_full, procurement_full)
            st.session_state.chat_history.append({"role": "user", "text": user_q})
            st.session_state.chat_history.append({"role": "assistant", "text": ans})
            st.rerun()
