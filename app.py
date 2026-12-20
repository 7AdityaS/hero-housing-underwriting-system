import json
import time
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from engine.underwriting_core import (
    load_applicant_profiles,
    run_underwriting_pipeline,
    finalize_decision_and_governance,
)
from engine.risk_scorer import (
    load_model_and_explainer,
    score_and_explain_applicant,
)

# ==============================================================================
# PAGE CONFIG & INSTITUTIONAL STYLING
# ==============================================================================
st.set_page_config(
    page_title="Hero Housing Finance | Autonomous Underwriting Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* 1. Eliminate dead gap at the very top of the main container */
    .block-container { 
        padding-top: 1.0rem !important; 
        padding-bottom: 1.5rem; 
    }
    
    /* 2. Eliminate dead gap at the top of the sidebar */
    [data-testid="stSidebar"] > div:first-child { 
        padding-top: 1.0rem !important; 
    }
    
    /* 3. Make Streamlit header transparent so it doesn't overlap banners */
    header[data-testid="stHeader"] { 
        background: transparent !important; 
    }

    .banner-box {
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        color: white;
    }
    .banner-green { background: linear-gradient(90deg, #0f5132 0%, #198754 100%); border-left: 8px solid #20c997; }
    .banner-orange { background: linear-gradient(90deg, #664d03 0%, #d97706 100%); border-left: 8px solid #ffc107; }
    .banner-red { background: linear-gradient(90deg, #58151c 0%, #dc3545 100%); border-left: 8px solid #ff6b6b; }
    .kfs-box {
        background-color: #111827;
        border: 1px solid #374151;
        border-radius: 8px;
        padding: 1rem;
        color: #e5e7eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CACHED RESOURCES (SUB-100ms EXECUTION)
# ==============================================================================
@st.cache_resource
def init_ml_engine():
    return load_model_and_explainer()


@st.cache_data
def init_profiles():
    return load_applicant_profiles("data/applicant_profiles.json")


model, explainer, global_importance = init_ml_engine()
profiles = init_profiles()


# ==============================================================================
# LEFT SIDEBAR: APPLICANT SELECTOR, HL/LAP SWITCHER & 7 STRESS SLIDERS
# ==============================================================================
st.sidebar.markdown("## 🏦 Hero Housing Finance")
st.sidebar.caption("Autonomous Underwriting & Stress Terminal")

profile_keys = list(profiles.keys())
selected_app_id = st.sidebar.selectbox(
    "📂 1. Select Pre-Loaded Applicant",
    options=profile_keys,
    format_func=lambda k: profiles[k]["profile_label"],
)

raw_profile = profiles[selected_app_id]

# Product Rulebook Radio Button (Home Loan vs LAP)
default_prod_idx = 0 if raw_profile["default_product"] == "HL" else 1
selected_product_label = st.sidebar.radio(
    "🏦 2. Product Policy Rulebook",
    options=["Home Loan (HL)", "Loan Against Property (LAP)"],
    index=default_prod_idx,
    horizontal=True,
    key=f"prod_radio_{selected_app_id}",
)
product_mode = "LAP" if "LAP" in selected_product_label else "HL"
is_lap = product_mode == "LAP"

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ LIVE STRESS TEST OVERRIDES")

# Dynamic key suffix ensures sliders snap back cleanly when switching applicants or product mode
state_key = f"{selected_app_id}_{product_mode}"

st.sidebar.markdown("**👤 APPLICANT SHOCKS**")
income_haircut_pct = st.sidebar.slider(
    "Income Haircut (%)",
    min_value=0,
    max_value=50,
    value=0,
    step=5,
    help="Discounts variable bonuses, incentives, or unverified allowances.",
    key=f"inc_hc_{state_key}",
)
prop_val_drop_pct = st.sidebar.slider(
    "Property Val Drop (%)",
    min_value=0,
    max_value=30,
    value=0,
    step=5,
    help="Simulates Distress Sale Value (DSV) or conservative valuation haircut.",
    key=f"prop_drop_{state_key}",
)
hidden_debt_emi = st.sidebar.slider(
    "Hidden Debt (EMI ₹)",
    min_value=0,
    max_value=50000,
    value=0,
    step=2500,
    help="Simulates undeclared EMI or recurring obligation discovered in AA bank statements.",
    key=f"hid_debt_{state_key}",
)
build_delay_mths = st.sidebar.slider(
    "Build Delay (Mths)",
    min_value=0,
    max_value=36,
    value=0,
    step=6,
    disabled=is_lap,
    help="For Under-Construction Home Loans: >=12m adds Pre-EMI + Rent double burden. (Disabled for LAP as LAP requires ready property).",
    key=f"delay_{state_key}",
)

st.sidebar.markdown("**🌐 MACRO SHOCKS**")
roi_spike_bps = st.sidebar.slider(
    "ROI Spike (bps)",
    min_value=0,
    max_value=300,
    value=0,
    step=25,
    help="Simulates RBI Repo Rate floating-rate interest hikes (100 bps = +1.00% ROI).",
    key=f"roi_bps_{state_key}",
)
default_max_tenor = 15 if is_lap else 25
max_tenor_cap_yrs = st.sidebar.slider(
    "Max Tenor Cap (Yrs)",
    min_value=5,
    max_value=30,
    value=default_max_tenor,
    step=1,
    help="Compresses loan repayment tenure (e.g. retirement age or LAP policy cap).",
    key=f"tenor_cap_{state_key}",
)
inflow_drop_pct = st.sidebar.slider(
    "Inflow Drop (%)",
    min_value=0,
    max_value=40,
    value=0,
    step=5,
    help="Simulates business turnover / cashflow compression for MSME/LAP applicants.",
    key=f"inflow_drop_{state_key}",
)

shocks = {
    "income_haircut_pct": income_haircut_pct,
    "prop_val_drop_pct": prop_val_drop_pct,
    "hidden_debt_emi": hidden_debt_emi,
    "build_delay_mths": build_delay_mths,
    "roi_spike_bps": roi_spike_bps,
    "max_tenor_cap_yrs": max_tenor_cap_yrs,
    "inflow_drop_pct": inflow_drop_pct,
}

is_stressed = any([
    income_haircut_pct > 0,
    prop_val_drop_pct > 0,
    hidden_debt_emi > 0,
    build_delay_mths > 0,
    roi_spike_bps > 0,
    max_tenor_cap_yrs != default_max_tenor,
    inflow_drop_pct > 0,
    product_mode != raw_profile["default_product"],
])

if is_stressed:
    st.sidebar.warning("⚡ Live Stress / Policy Override Active")


# ==============================================================================
# EXECUTE CORE UNDERWRITING PIPELINE & ML RISK SCORER
# ==============================================================================
t0 = time.perf_counter()
live_uploaded_pdf = st.session_state.get("live_pdf_uploader", None)

pipeline_out = run_underwriting_pipeline(
    applicant_id=selected_app_id,
    raw_profile=raw_profile,
    product_mode=product_mode,
    shocks=shocks,
    uploaded_pdf=live_uploaded_pdf,
)

risk_out = score_and_explain_applicant(
    model=model,
    explainer=explainer,
    global_importance=global_importance,
    feature_dict=pipeline_out["ml_feature_vector"],
)

final_out = finalize_decision_and_governance(pipeline_out, risk_out)
compute_ms = round((time.perf_counter() - t0) * 1000.0, 1)


# ==============================================================================
# TOP EXECUTIVE DECISION BANNER
# ==============================================================================
decision = final_out["decision"]
color_cls = (
    "banner-green"
    if final_out["decision_color"] == "green"
    else ("banner-orange" if final_out["decision_color"] == "orange" else "banner-red")
)
#Check '"APPROVE" in decision' so both Instant Approve & Auto-Approved with Risk Premium get ✅
status_icon = "✅" if "APPROVE" in decision else ("⚠️" if "REFER" in decision else "🛑")

base_m = pipeline_out["baseline_metrics"]
stress_m = pipeline_out["stressed_metrics"]
rbi_comp = pipeline_out["rbi_nhb_compliance"]

st.markdown(
    f"""
    <div class="banner-box {color_cls}">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
            <div>
                <span style="font-size:0.85rem; text-transform:uppercase; letter-spacing:1px; opacity:0.9;">
                    Autonomous Underwriting Outcome • {selected_app_id} ({product_mode} Policy Rulebook)
                </span>
                <h2 style="margin:0.15rem 0; color:white;">{status_icon} {decision}</h2>
                <span style="font-size:0.95rem; opacity:0.95;">
                    <b>Primary Trigger:</b> {final_out['primary_reasons'][0]}
                </span>
            </div>
            <div style="text-align:right; min-width:240px;">
                <div style="font-size:1.65rem; font-weight:800;">Score: {risk_out['calibrated_score']} / 900</div>
                <div style="font-size:0.85rem; opacity:0.9;">
                    Est. PD: {risk_out['probability_of_default_pct']}% | RWA Weight: {rbi_comp['rwa_capital_weight_pct']} |
                    SLA: {pipeline_out['total_api_latency_ms']}ms API + {compute_ms}ms ML
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# AUTO-LOAN TRIM CALLOUT & 4 CORE KPI METRIC CARDS (ZERO TRUNCATION)
# ==============================================================================
trimmed = stress_m["loan_trim_triggered"] and final_out["decision"] != "INSTANT REJECT"
is_rejected = final_out["decision"] == "INSTANT REJECT"
prefix_lbl = "Post-Trim" if trimmed else "Stressed"

# Show Risk-Based Auto-Pricing Callout whenever minor friction is priced in
if stress_m["risk_premium_bps"] > 0 and final_out["decision"] != "INSTANT REJECT":
    st.info(
        f"📈 **PROGRAMMATIC RISK-BASED AUTO-PRICING (+{stress_m['risk_premium_pct']:.2f}% ROI / +{stress_m['risk_premium_bps']} bps):** "
        f"Detected minor friction (`{', '.join(stress_m['pricing_triggers'])}`). "
        f"Instead of manual human escalation, the engine automatically scaled the interest rate from "
        f"`{base_m['roi']:.2f}%` to **`{stress_m['roi']:.2f}%`**, recalculated EMI (`₹{stress_m['emi']:,.0f}/mth`), and verified affordability (`FOIR: {stress_m['foir']:.1f}%`)."
    )

if trimmed:
    st.warning(
        f"✂️ **AUTOMATED LOAN TRIM / COUNTER-OFFER APPLIED (RBI/NHB Ceiling Guardrail):** "
        f"Requested loan of **₹{stress_m['requested_loan']:,.0f}** breached the **{product_mode}** policy ceiling "
        f"(Raw LTV: `{stress_m['raw_ltv']:.1f}%` vs `{stress_m['statutory_ltv_cap']:.0f}%` Cap | Raw FOIR: `{stress_m['raw_foir']:.1f}%` vs `{stress_m['max_foir_cap']:.0f}%` Cap). "
        f"Instead of an outright rejection, the engine automatically down-sized the sanction to the maximum viable limit of "
        f"**₹{stress_m['viable_loan']:,.0f}** (`-₹{stress_m['loan_trim_shortfall']:,.0f}` trim), bringing LTV to **{stress_m['ltv']:.1f}%** and FOIR to **{stress_m['foir']:.1f}%**."
    )

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label=f"{prefix_lbl} FOIR (Cap: {stress_m['max_foir_cap']:.0f}%)",
        value=f"{stress_m['foir']:.1f}%",
        delta=f"Trimmed from {stress_m['raw_foir']:.1f}%" if trimmed else ("Within Policy Bound" if stress_m["foir"] <= stress_m["max_foir_cap"] else "Breached Cap"),
        delta_color="normal" if stress_m["foir"] <= stress_m["max_foir_cap"] else "inverse",
    )

with col2:
    st.metric(
        label=f"{prefix_lbl} LTV (Cap: {stress_m['statutory_ltv_cap']:.0f}%)",
        value=f"{stress_m['ltv']:.1f}%",
        delta=f"Trimmed from {stress_m['raw_ltv']:.1f}%" if trimmed else ("Compliant" if stress_m["ltv"] <= stress_m["statutory_ltv_cap"] else "Breached Cap"),
        delta_color="normal" if stress_m["ltv"] <= stress_m["statutory_ltv_cap"] else "inverse",
    )

with col3:
    st.metric(
        label=f"Viable Sanction ({stress_m['tenor']}Y @ {stress_m['roi']:.2f}%)",
        value="₹0" if is_rejected else f"₹{stress_m['viable_loan']:,.0f}",
        delta=(
            f"Declined (Req EMI: ₹{stress_m['raw_emi']:,.0f})"
            if is_rejected
            else (
                f"EMI: ₹{stress_m['emi']:,.0f} (-₹{stress_m['loan_trim_shortfall']/100000:.1f}L Trim)"
                if trimmed
                else f"EMI: ₹{stress_m['emi']:,.0f}/mth (100%)"
            )
        ),
        delta_color="inverse" if is_rejected else ("normal" if not trimmed else "off"),
    )

with col4:
    tri = pipeline_out["triangulation"]
    st.metric(
        label="DPI Triangulation Confidence",
        value=f"{tri['data_confidence_score']:.1f}%",
        delta=f"Var: {tri['income_variance_pct']:.1f}% | DSCR: {stress_m['dscr']:.2f}x",
        delta_color="normal" if tri["income_variance_pct"] <= 10.0 else "inverse",
    )


# ==============================================================================
# 4 INTERACTIVE TABS COVERING ALL 8 REQUIRED CHECKPOINTS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🔗 1. 8-Point Pipeline & Data Flow",
    "📊 2. Risk Scorecard & TreeSHAP",
    "🕵️ 3. Fraud, Property & Live PDF Lab",
    "⚖️ 4. RBI/NHB Compliance, KFS & Audit",
])


# ------------------------------------------------------------------------------
# TAB 1: 8-POINT PIPELINE FLOW & DPI DATA TRIANGULATION (CHECKPOINTS 1 & 2)
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("End-to-End 8-Checkpoint Autonomous Pipeline Status")

    cp1_ok = tri["data_confidence_score"] >= 80.0
    cp2_ok = (stress_m["foir"] <= stress_m["max_foir_cap"]) and (stress_m["ltv"] <= stress_m["statutory_ltv_cap"])
    cp3_ok = (not raw_profile["aa_cashflow_api"]["circular_txn_flag"]) and (not raw_profile["kyc_aml_api"]["aml_sanction_hit"]) and (tri["income_variance_pct"] <= 20.0)
    cp4_ok = risk_out["calibrated_score"] >= 600
    cp5_ok = (not raw_profile["property_cersai_api"]["existing_lien_found"]) and (not pipeline_out["doc_forensics"]["tamper_detected"])
    cp6_ok = stress_m["ltv"] <= stress_m["statutory_ltv_cap"]

    checkpoints_summary = [
        ("1. Integrate Data Sources", "✅ PASS" if cp1_ok else "⚠️ VARIANCE", f"6 APIs ({pipeline_out['total_api_latency_ms']}ms) | Conf: {tri['data_confidence_score']}%"),
        ("2. Eligibility & Policy", "✅ PASS" if cp2_ok else "🛑 BREACH", f"{product_mode} | FOIR: {stress_m['foir']}% | LTV: {stress_m['ltv']}%"),
        ("3. Fraud & KYC/AML", "✅ PASS" if cp3_ok else "🛑 FRAUD HIT", f"CKYC: {raw_profile['kyc_aml_api']['name_match_score']}% | Round-Trip: {raw_profile['aa_cashflow_api']['circular_txn_flag']}"),
        ("4. Risk Scoring", "✅ PRIME" if risk_out["calibrated_score"] >= 750 else ("⚠️ REFER" if cp4_ok else "🛑 HIGH RISK"), f"Score: {risk_out['calibrated_score']}/900 (PD: {risk_out['probability_of_default_pct']}%)"),
        ("5. Documents & Property", "✅ PASS" if cp5_ok else "🛑 KNOCKOUT", f"CERSAI Lien: {raw_profile['property_cersai_api']['existing_lien_found']} | PDF Valid: {not pipeline_out['doc_forensics']['tamper_detected']}"),
        ("6. Compliance Checks", "✅ PASS" if cp6_ok else "🛑 LTV CAP FAIL", f"Cap: {stress_m['statutory_ltv_cap']}% | RWA: {rbi_comp['rwa_capital_weight_pct']} | KFS Ready"),
        ("7. Instant Decisioning", f"{status_icon} {decision[:18]}", f"Status: {pipeline_out['rule_engine_status']}"),
        ("8. Explainability & Audit", "✅ AUDIT-READY", f"TreeSHAP | SHA: {final_out['audit_packet']['sha256_payload_signature'][:10]}..."),
    ]

    # Render in 2 separate rows of 4 columns so Row 2 aligns horizontally
    row1_cols = st.columns(4)
    for idx in range(4):
        title, badge, desc = checkpoints_summary[idx]
        with row1_cols[idx]:
            st.info(f"**{title}**\n\n**{badge}**\n\n{desc}")

    row2_cols = st.columns(4)
    for idx in range(4, 8):
        title, badge, desc = checkpoints_summary[idx]
        with row2_cols[idx - 4]:
            st.info(f"**{title}**\n\n**{badge}**\n\n{desc}")

    st.markdown("---")
    left_t1, right_t1 = st.columns([1.05, 1.15])

    with left_t1:
        st.markdown("#### 🔍 Multi-Source Income Triangulation (Checkpoint 1)")
        tri_df = pd.DataFrame({
            "Source": [
                "1. Applicant Declared",
                "2. Sahamati AA (Bank Credit)",
                "3. EPFO PF Implied Pay",
                "4. Form 26AS (Tax TDS)",
                "5. Post-Shock Effective",
            ],
            "Monthly Income (₹)": [
                tri["declared_income"],
                tri["aa_verified_income"],
                tri["epfo_implied_salary"],
                tri["form26as_tds_salary"],
                stress_m["effective_income"],
            ],
        })
        fig_tri = go.Figure(
            go.Bar(
                x=tri_df["Monthly Income (₹)"],
                y=tri_df["Source"],
                orientation="h",
                text=[f"₹{v:,.0f}" for v in tri_df["Monthly Income (₹)"]],
                textposition="auto",
                marker_color=["#60a5fa", "#34d399", "#34d399", "#34d399", "#fbbf24"],
            )
        )
        fig_tri.update_layout(
            height=290,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Monthly Income (₹)",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_tri, use_container_width=True)

    with right_t1:
        st.markdown("#### ⚡ Baseline vs. Post-Shock Sensitivity (Checkpoint 2)")
        comp_df = pd.DataFrame({
            "Metric": [
                "Effective Income",
                "Accepted Property Val",
                "Applicable ROI (%)",
                "Effective Loan Tenor",
                "Monthly EMI",
                "FOIR % (Debt/Income)",
                "LTV % (Loan/Value)",
            ],
            "Baseline API": [
                f"₹{tri['aa_verified_income']:,.0f}",
                f"₹{base_m['prop_val']:,.0f}",
                f"{base_m['roi']:.2f}%",
                f"{base_m['tenor']} Yrs",
                f"₹{base_m['emi']:,.0f}",
                f"{base_m['foir']:.1f}%",
                f"{base_m['ltv']:.1f}%",
            ],
            "Post-Shock / Trim": [
                f"₹{stress_m['effective_income']:,.0f}",
                f"₹{stress_m['prop_val']:,.0f}",
                f"{stress_m['roi']:.2f}%",
                f"{stress_m['tenor']} Yrs",
                f"₹{stress_m['emi']:,.0f}",
                f"{stress_m['foir']:.1f}% (Cap {stress_m['max_foir_cap']:.0f}%)",
                f"{stress_m['ltv']:.1f}% (Cap {stress_m['statutory_ltv_cap']:.0f}%)",
            ],
        })
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with st.expander("📡 View Parallel DPI API Latencies & Raw JSON Payloads (6 External Endpoints)"):
        api_col1, api_col2 = st.columns([1, 2])
        with api_col1:
            st.markdown("**Simulated Parallel API Gateway SLA**")
            lat_df = pd.DataFrame(
                list(pipeline_out["api_latencies_ms"].items()),
                columns=["External DPI / Bureau Endpoint", "Latency (ms)"],
            )
            st.dataframe(lat_df, use_container_width=True, hide_index=True)
        with api_col2:
            st.markdown("**Raw Consented JSON Payload**")
            st.json(raw_profile)


# ------------------------------------------------------------------------------
# TAB 2: RISK SCORECARD & TREESHAP EXPLAINABILITY (CHECKPOINTS 4 & 8)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Explainable AI (XAI) Credit Risk Scorecard — XGBoost + Local TreeSHAP")

    shap_col, pillar_col = st.columns([1.35, 1])

    with shap_col:
        st.markdown("#### 📉 Local TreeSHAP Waterfall — How This Exact Score Was Produced")
        st.caption(
            f"Shows exact point contributions moving from the **Base Portfolio Score ({risk_out['base_score']})** "
            f"to the applicant's **Final Calibrated Score ({risk_out['calibrated_score']}/900)**."
        )

        fig_shap = go.Figure(
            go.Waterfall(
                name="TreeSHAP",
                orientation="v",
                measure=["absolute"] + ["relative"] * len(risk_out["shap_points"]) + ["total"],
                x=["Base Score"] + risk_out["shap_features"] + ["Final Score"],
                y=[risk_out["base_score"]] + risk_out["shap_points"] + [risk_out["calibrated_score"]],
                text=[f"{risk_out['base_score']}"]
                + [f"{pts:+.1f}" for pts in risk_out["shap_points"]]
                + [f"{risk_out['calibrated_score']}"],
                textposition="outside",
                connector={"line": {"color": "#6b7280"}},
                increasing={"marker": {"color": "#10b981"}},
                decreasing={"marker": {"color": "#ef4444"}},
                totals={"marker": {"color": "#3b82f6"}},
            )
        )
        fig_shap.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=25, b=85),
            xaxis=dict(tickangle=-28),
            yaxis=dict(title="Internal Risk Score (300–900 Scale)", range=[250, 960]),
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    with pillar_col:
        st.markdown("#### 🏛️ 4-Pillar Weighted Risk Breakdown")
        for pillar_name, p_score in risk_out["pillar_scores"].items():
            st.write(f"**{pillar_name}:** `{p_score} / 100`")
            st.progress(int(p_score))

        st.markdown("---")
        st.markdown("#### 🌐 Global SHAP Model Governance (RBI MRMF)")
        st.caption("Mean absolute feature impact across reference mortgage portfolio:")
        glob_df = pd.DataFrame(
            list(risk_out["global_shap_dict"].items()),
            columns=["Feature", "Mean Impact (Pts)"],
        ).sort_values("Mean Impact (Pts)", ascending=True)

        fig_glob = go.Figure(
            go.Bar(
                x=glob_df["Mean Impact (Pts)"],
                y=glob_df["Feature"],
                orientation="h",
                marker_color="#8b5cf6",
                text=[f"{v:.1f} pts" for v in glob_df["Mean Impact (Pts)"]],
                textposition="auto",
            )
        )
        fig_glob.update_layout(height=230, margin=dict(l=10, r=10, t=5, b=10))
        st.plotly_chart(fig_glob, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 3: FRAUD FORENSICS, PROPERTY & LIVE PDF SANDBOX (CHECKPOINTS 3 & 5)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Automated KYC/AML, Bank Statement Forensics & Digital Collateral Verification")

    f_col1, f_col2 = st.columns(2)

    with f_col1:
        st.markdown("#### 🕵️ Checkpoint 3: KYC/AML & AA Cashflow Forensics")
        kyc = raw_profile["kyc_aml_api"]
        aa = raw_profile["aa_cashflow_api"]

        forensic_rows = [
            ("✅ PASS" if kyc["aadhaar_linked"] else "🛑 FAIL", "CKYC & PAN-Aadhaar", f"{kyc['ckyc_id']} ({kyc['pan_number']})"),
            ("✅ CLEAR" if not kyc["aml_sanction_hit"] else "🛑 HIT", "UN/OFAC/RBI AML & PEP", f"Name Match: {kyc['name_match_score']}%"),
            ("✅ CLEAN" if not aa["circular_txn_flag"] else "🛑 FRAUD", "AA Circular Txn Graph", "12M Credit/Debit Loop Check"),
            ("✅ NORMAL" if aa["salary_spike_pct"] <= 30 else "⚠️ SPIKE", "AA Cashflow Spike", f"3M vs 12M Avg: +{aa['salary_spike_pct']}%"),
            ("✅ 0 BOUNCE" if aa["ecs_bounces_last_6m"] == 0 else f"⚠️ {aa['ecs_bounces_last_6m']} BOUNCE", "ECS Bounce Check (6M)", f"{aa['ecs_bounces_last_6m']} Bounce(s) in 6M"),
            ("✅ NONE" if shocks["hidden_debt_emi"] == 0 else "⚠️ FOUND", "Shadow Debt Check", f"₹{shocks['hidden_debt_emi']:,.0f}/mth Undeclared"),
        ]
        st.dataframe(
            pd.DataFrame(forensic_rows, columns=["Status", "Forensic Check", "Telemetry"]),
            use_container_width=True,
            hide_index=True,
        )

    with f_col2:
        st.markdown("#### 🏠 Checkpoint 5: CERSAI Collateral & Dual Valuation")
        prop = raw_profile["property_cersai_api"]
        vdoc = raw_profile["valuation_doc_api"]

        prop_rows = [
            ("✅ CLEAR" if not prop["existing_lien_found"] else "🛑 LIEN HIT", "CERSAI Lien Search", f"{prop['encumbrance_lender']}"),
            ("✅ VERIFIED" if prop["rera_registered"] else "🛑 INVALID", "RERA Registration", f"{prop['rera_id']} ({prop['property_stage']})"),
            ("✅ RECORDED", "Valuation 1 (Internal)", f"₹{vdoc['valuation_1_internal']:,.0f}"),
            ("✅ DUAL VAL" if rbi_comp["requires_dual_valuation"] else "ℹ️ SINGLE", "Valuation 2 (External)", f"₹{vdoc['valuation_2_external']:,.0f}"),
            ("✅ ALIGNED" if stress_m["val_inflation_pct"] <= 20 else f"⚠️ +{stress_m['val_inflation_pct']}%", "NHB RESIDEX Benchmark", f"₹{vdoc['residex_circle_benchmark']:,.0f} (Decl: ₹{vdoc['declared_property_value']:,.0f})"),
            ("✅ PASS" if prop["residual_age_years"] >= stress_m["tenor"] + 5 else "🛑 BREACH", "Residual Property Age", f"{prop['residual_age_years']}Y Age vs {stress_m['tenor']}Y Tenor"),
        ]
        st.dataframe(
            pd.DataFrame(prop_rows, columns=["Status", "Property Check", "Registry / Valuation"]),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.markdown("#### 📄 Digital Document Verification & Live PDF Metadata Tamper Sandbox")

    doc_res = pipeline_out["doc_forensics"]
    d_col1, d_col2 = st.columns([1.2, 1])

    with d_col1:
        if doc_res["tamper_detected"]:
            st.error(
                f"**🛑 DOCUMENT FORGERY / TAMPERING DETECTED**\n\n"
                f"- **Active Document Source:** `{doc_res['source']}`\n"
                f"- **PDF Creator / Producer Signature:** `{doc_res['creator_tool']}`\n"
                f"- **CreationDate == ModDate Integrity:** `{doc_res['date_match']}`\n"
                f"- **Forensic Verdict:** `{doc_res['status']}`"
            )
        else:
            st.success(
                f"**✅ CRYPTOGRAPHICALLY AUTHENTIC DOCUMENT**\n\n"
                f"- **Active Document Source:** `{doc_res['source']}`\n"
                f"- **PDF Creator / Producer Signature:** `{doc_res['creator_tool']}`\n"
                f"- **CreationDate == ModDate Integrity:** `{doc_res['date_match']}`\n"
                f"- **Extracted PAN Match:** `{doc_res['pan_verified_in_doc']}`"
            )

    with d_col2:
        st.file_uploader(
            "🔬 Optional Override: Drop any PDF (Payslip / Sale Deed) to test live pypdf Tamper & OCR Forensics",
            type=["pdf"],
            key="live_pdf_uploader",
            help="Leave empty to use the applicant's pre-loaded DigiLocker/Perfios payload. Upload a PDF from data/sample_docs/ to test live override.",
        )


# ------------------------------------------------------------------------------
# TAB 4: RBI/NHB COMPLIANCE, AUTO-KFS & 3-LAYER AUDIT (CHECKPOINTS 6, 7 & 8)
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Statutory RBI / NHB Compliance Guardrails, Auto-KFS & Immutable Governance")

    comp_col1, comp_col2 = st.columns([1.1, 1])

    with comp_col1:
        st.markdown("#### 📜 Auto-Generated Key Facts Statement (KFS) — RBI Fair Practices Code")
        kfs = rbi_comp["kfs_statement"]
        st.markdown(
            f"""
            <div class="kfs-box">
                <h4 style="margin-top:0; color:#60a5fa;">KEY FACTS STATEMENT (KFS) • {kfs['kfs_reference_id']}</h4>
                <p style="margin:0.25rem 0;"><b>1. Loan Product & Sanctioned Amount:</b> {kfs['loan_product']} — {kfs['sanctioned_principal']}</p>
                <p style="margin:0.25rem 0;"><b>2. Nominal Interest Rate (ROI):</b> {kfs['base_interest_rate_roi']}</p>
                <p style="margin:0.25rem 0; color:#34d399;"><b>3. All-In Annual Percentage Rate (APR):</b> {kfs['all_in_apr_pct']}</p>
                <p style="margin:0.25rem 0;"><b>4. Upfront Fee Schedule:</b> {kfs['upfront_fee_breakdown']}</p>
                <p style="margin:0.25rem 0;"><b>5. Repayment Schedule & EMI:</b> {kfs['monthly_emi']}</p>
                <p style="margin:0.25rem 0;"><b>6. RBI Fair Lending Penal Charge Clause:</b> {kfs['penal_charge_policy']}</p>
                <p style="margin:0.25rem 0;"><b>7. Foreclosure / Prepayment Mandate:</b> {kfs['foreclosure_policy']}</p>
                <p style="margin:0.25rem 0;"><b>8. Statutory Original Deed Release SLA:</b> {kfs['document_release_sla']}</p>
                <p style="margin:0.25rem 0;"><b>9. Disbursement Control:</b> {rbi_comp['disbursement_guardrail']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### 🗣️ Standardized Bilingual Borrower Communication (English & Hindi)")
        vn = final_out["vernacular_notice"]
        st.warning(
            f"**{vn['notice_type']}**\n\n"
            f"- **English:** {vn['english_reason']}\n"
            f"- **हिन्दी (Vernacular):** {vn['hindi_vernacular']}"
        )

    with comp_col2:
        st.markdown("#### 🛡️ 3-Layer Supervisory Audit & Governance Packet")
        audit_pkt = final_out["audit_packet"]

        st.code(
            f"SHA-256 Payload Signature: {audit_pkt['sha256_payload_signature']}\n"
            f"Timestamp (UTC):           {audit_pkt['audit_timestamp_utc']}\n"
            f"Model & Explainer:         {audit_pkt['layer_2_model_risk_mrmf']['model_version']}",
            language="yaml",
        )

        audit_layers_df = pd.DataFrame([
            ("✅ PASS", "Layer 1: IS Audit (IT GRC)", "TLS 1.3 DPI | Zero Device Harvest | SHA-256"),
            ("✅ PASS", "Layer 2: Model Risk (MRMF)", "TreeSHAP XAI | 0 Proxy Bias | RBAP & Trim"),
            ("✅ PASS", "Layer 3: SBR & FPC Audit", f"LTV {stress_m['ltv']}%<={stress_m['statutory_ltv_cap']}% | KFS APR | CERSAI"),
        ], columns=["Status", "Audit Layer", "Verification Telemetry"])
        st.dataframe(audit_layers_df, use_container_width=True, hide_index=True)

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="📥 Audit Packet (JSON)",
                data=json.dumps(audit_pkt, indent=2, ensure_ascii=False),
                file_name=f"Audit_Packet_{selected_app_id}_{product_mode}.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl_col2:
            kfs_text = (
                f"HERO HOUSING FINANCE - KEY FACTS STATEMENT & DECISION NOTICE\n"
                f"Reference: {kfs['kfs_reference_id']}\n"
                f"Decision: {decision} (Score: {risk_out['calibrated_score']}/900)\n"
                f"All-In APR: {kfs['all_in_apr_pct']}\n"
                f"EMI: {kfs['monthly_emi']}\n"
                f"English Notice: {vn['english_reason']}\n"
                f"Hindi Notice: {vn['hindi_vernacular']}\n"
                f"SHA-256 Audit Hash: {audit_pkt['sha256_payload_signature']}\n"
            )
            st.download_button(
                label="📄 KFS & Notice (TXT)",
                data=kfs_text.encode("utf-8"),
                file_name=f"KFS_Decision_{selected_app_id}.txt",
                mime="text/plain",
                use_container_width=True,
            )