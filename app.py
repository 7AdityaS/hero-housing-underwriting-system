import html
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
# PAGE CONFIG & INSTITUTIONAL UI STYLING
# ==============================================================================
st.set_page_config(
    page_title="Hero Housing Finance | Underwriting Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Clean page chrome & tighter top spacing */
    .block-container {
        padding-top: 1.05rem !important;
        padding-bottom: 2rem;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.05rem !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    [data-testid="stAppDeployButton"],
    [data-testid="stDeployButton"],
    [data-testid="stHeaderActionElements"] {
        display: none !important;
    }

    /* Option A: Clean flat KPI subtext (removes cramped pill bubble & arrows) */
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] > div {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 0 !important;
        margin-top: 0.15rem !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        gap: 0 !important;
    }
    [data-testid="stMetricDelta"] svg {
        display: none !important;
    }

    /* Sidebar modular type scale & spacing */
    .brand-title {
        font-size: 1.42rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.015em;
        line-height: 1.2;
        margin-bottom: 0.2rem;
    }
    .brand-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-bottom: 1.1rem;
    }
    .sidebar-section {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #cbd5e1;
        margin: 1rem 0 0.5rem 0;
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] {
        gap: 0.42rem;
    }
    [data-testid="stSidebar"] .stRadio label p {
        font-size: 0.95rem !important;
        color: #e2e8f0;
        line-height: 1.35;
    }
    .profile-meta {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 0.78rem 0.9rem;
        font-size: 0.88rem;
        color: #cbd5e1;
        line-height: 1.5;
        margin: 0.55rem 0 0.95rem 0;
    }
    .profile-meta-name {
        font-size: 0.98rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }
    .profile-meta-tag {
        color: #94a3b8;
        font-size: 0.84rem;
        margin-bottom: 0.45rem;
    }
    .profile-meta-stats {
        display: flex;
        justify-content: space-between;
        gap: 0.5rem;
        padding-top: 0.45rem;
        border-top: 1px solid #1f2937;
        font-size: 0.85rem;
    }
    .profile-meta-stats strong {
        color: #f8fafc;
    }

    /* Full-width proportionally divided navigation tabs (BaseWeb selectors) */
    [data-baseweb="tab-list"] {
        display: flex !important;
        width: 100% !important;
        gap: 0.45rem !important;
        border-bottom: 1px solid #1f2937 !important;
        margin-bottom: 0.85rem !important;
    }
    [data-baseweb="tab-highlight"],
    [data-baseweb="tab-border"] {
        display: none !important;
    }
    button[data-baseweb="tab"] {
        flex: 1 1 0% !important;
        width: 25% !important;
        justify-content: center !important;
        padding: 0.68rem 0.75rem !important;
        margin: 0 !important;
        border-radius: 8px 8px 0 0 !important;
        border-bottom: 2px solid transparent !important;
        background: rgba(17, 24, 39, 0.45) !important;
        transition: background 0.15s ease !important;
    }
    button[data-baseweb="tab"]:hover {
        background: rgba(30, 41, 59, 0.85) !important;
    }
    button[data-baseweb="tab"] p {
        font-size: 0.94rem !important;
        font-weight: 600 !important;
        color: #94a3b8 !important;
        white-space: nowrap !important;
    }
    button[data-baseweb="tab"]:hover p {
        color: #e2e8f0 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #111827 !important;
        border-bottom: 2px solid #ef4444 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #f8fafc !important;
    }

    /* Executive decision banner (div avoids clickable anchor link) */
    .decision-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 0.85rem;
        display: grid;
        grid-template-columns: minmax(0, 1fr) auto;
        gap: 1.25rem;
        align-items: center;
    }
    .accent-green { border-left: 5px solid #10b981; }
    .accent-amber { border-left: 5px solid #f59e0b; }
    .accent-red   { border-left: 5px solid #ef4444; }

    .decision-eyebrow {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .decision-heading {
        font-size: 1.48rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
        margin-bottom: 0.35rem;
    }
    .decision-reason {
        font-size: 0.9rem;
        color: #cbd5e1;
        line-height: 1.45;
    }
    .decision-score-box {
        text-align: right;
        border-left: 1px solid #1f2937;
        padding-left: 1.25rem;
        min-width: 210px;
    }
    .score-num {
        font-size: 1.78rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.1;
    }
    .score-num span {
        font-size: 0.96rem;
        font-weight: 500;
        color: #94a3b8;
    }
    .score-meta {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 0.32rem;
        line-height: 1.45;
    }

    /* Compact callout strips */
    .note-strip {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 0.78rem 1rem;
        margin-bottom: 0.65rem;
        font-size: 0.88rem;
        color: #e2e8f0;
        line-height: 1.5;
    }
    .note-blue  { border-left: 4px solid #3b82f6; }
    .note-amber { border-left: 4px solid #f59e0b; }
    .note-title {
        font-weight: 600;
        color: #f8fafc;
        margin-bottom: 0.15rem;
    }

    /* Uniform 8-checkpoint grid cards & shared semantic badges */
    .cp-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 0.88rem 0.98rem;
        min-height: 114px;
        margin-bottom: 0.75rem;
    }
    .cp-title {
        font-size: 0.86rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 0.45rem;
    }
    .status-badge {
        display: inline-block;
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        white-space: nowrap;
        text-transform: uppercase;
    }
    .cp-card .status-badge {
        margin-bottom: 0.45rem;
    }
    .badge-green   { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .badge-amber   { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .badge-red     { background: rgba(239, 68, 68, 0.16);  color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); }
    .badge-neutral { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.30); }

    .cp-desc {
        font-size: 0.8rem;
        color: #94a3b8;
        line-height: 1.42;
    }

    /* Clean wrapping tables with semantic status pills (Tabs 3 & 4) */
    .ui-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 8px;
        overflow: hidden;
        font-size: 0.86rem;
        margin-bottom: 0.85rem;
    }
    .ui-table th {
        text-align: left;
        padding: 0.62rem 0.8rem;
        background: #0f172a;
        color: #94a3b8;
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        border-bottom: 1px solid #1f2937;
    }
    .ui-table td {
        padding: 0.64rem 0.8rem;
        color: #e2e8f0;
        border-bottom: 1px solid #1f2937;
        vertical-align: middle;
        line-height: 1.4;
        word-break: break-word;
    }
    .ui-table tr:last-child td {
        border-bottom: none;
    }
    .ui-table td.col-status {
        width: 112px;
        white-space: nowrap;
    }
    .ui-table td.col-check {
        font-weight: 600;
        color: #f1f5f9;
        width: 34%;
    }
    .ui-table td.col-detail {
        color: #cbd5e1;
    }

    /* Wrapping SHA-256 Digest & Governance metadata box */
    .digest-box {
        background: #0f172a;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.85rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.8rem;
        line-height: 1.6;
        color: #cbd5e1;
    }
    .digest-row {
        display: flex;
        gap: 0.6rem;
        align-items: baseline;
    }
    .digest-key {
        color: #fbbf24;
        min-width: 118px;
        flex-shrink: 0;
    }
    .digest-val {
        color: #e2e8f0;
        word-break: break-all;
    }

    /* KFS Box */
    .kfs-box {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        color: #e2e8f0;
        font-size: 0.87rem;
        line-height: 1.55;
        margin-bottom: 1rem;
    }
    .kfs-box h4 {
        margin: 0 0 0.65rem 0;
        font-size: 0.96rem;
        color: #93c5fd;
    }
    .kfs-box p {
        margin: 0.32rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CACHED RESOURCES & HELPERS
# ==============================================================================
@st.cache_resource
def init_ml_engine():
    return load_model_and_explainer()


@st.cache_data
def init_profiles():
    return load_applicant_profiles("data/applicant_profiles.json")


def parse_profile_label(raw_label):
    if "(" in raw_label:
        head, tail = raw_label.split("(", 1)
        return head.strip(), tail.rstrip(")").strip()
    return raw_label.strip(), ""


def fmt_inr_compact(amount):
    if amount >= 100000:
        return f"₹{amount / 100000:.2f}L"
    return f"₹{amount:,.0f}"


def render_status_table(rows, headers):
    """Render a clean wrapping dark table with semantic color pills."""
    head_html = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body_parts = []
    for status_text, tone, check_name, detail_text in rows:
        body_parts.append(
            f"<tr>"
            f'<td class="col-status"><span class="status-badge badge-{tone}">{html.escape(status_text)}</span></td>'
            f'<td class="col-check">{html.escape(check_name)}</td>'
            f'<td class="col-detail">{html.escape(detail_text)}</td>'
            f"</tr>"
        )
    table_html = (
        f'<table class="ui-table">'
        f"<thead><tr>{head_html}</tr></thead>"
        f"<tbody>{''.join(body_parts)}</tbody>"
        f"</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


model, explainer, global_importance = init_ml_engine()
profiles = init_profiles()


# ==============================================================================
# LEFT SIDEBAR: APPLICANT SELECTOR, HL/LAP SWITCHER & 7 STRESS SLIDERS
# ==============================================================================
st.sidebar.markdown(
    """
    <div class="brand-title">Hero Housing Finance</div>
    <div class="brand-sub">Underwriting &amp; Stress Workbench</div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="sidebar-section">1. Applicant Profile</div>', unsafe_allow_html=True)
profile_keys = list(profiles.keys())

selected_app_id = st.sidebar.radio(
    "Select Applicant",
    options=profile_keys,
    format_func=lambda k: parse_profile_label(profiles[k]["profile_label"])[0].replace(": ", " · "),
    label_visibility="collapsed",
)

raw_profile = profiles[selected_app_id]
short_name, scenario_note = parse_profile_label(raw_profile["profile_label"])
st.sidebar.markdown(
    f"""
    <div class="profile-meta">
        <div class="profile-meta-name">{html.escape(short_name)}</div>
        <div class="profile-meta-tag">{html.escape(scenario_note) if scenario_note else "Pre-loaded applicant profile"}</div>
        <div class="profile-meta-stats">
            <div>Requested<br><strong>{fmt_inr_compact(raw_profile["requested_loan_amount"])}</strong></div>
            <div style="text-align:right;">Declared Income<br><strong>₹{raw_profile["declared_monthly_income"]:,.0f}/mo</strong></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="sidebar-section">2. Product Policy</div>', unsafe_allow_html=True)
default_prod_idx = 0 if raw_profile["default_product"] == "HL" else 1
selected_product_label = st.sidebar.radio(
    "Product Policy Rulebook",
    options=["Home Loan (HL)", "Loan Against Property (LAP)"],
    index=default_prod_idx,
    key=f"prod_radio_{selected_app_id}",
    label_visibility="collapsed",
)
product_mode = "LAP" if "LAP" in selected_product_label else "HL"
is_lap = product_mode == "LAP"

st.sidebar.markdown('<div class="sidebar-section" style="border-top: 1px solid #1f2937; padding-top: 0.85rem; margin-top: 0.15rem;">3. Stress Test Overrides</div>', unsafe_allow_html=True)
state_key = f"{selected_app_id}_{product_mode}"

st.sidebar.caption("Applicant Shocks")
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
    "Property Valuation Drop (%)",
    min_value=0,
    max_value=30,
    value=0,
    step=5,
    help="Simulates distress sale value or conservative valuation haircut.",
    key=f"prop_drop_{state_key}",
)
hidden_debt_emi = st.sidebar.slider(
    "Hidden Debt EMI (₹/mo)",
    min_value=0,
    max_value=50000,
    value=0,
    step=2500,
    help="Simulates undeclared monthly obligations found in bank statements.",
    key=f"hid_debt_{state_key}",
)
build_delay_mths = st.sidebar.slider(
    "Construction Delay (Months)",
    min_value=0,
    max_value=36,
    value=0,
    step=6,
    disabled=is_lap,
    help="For under-construction Home Loans: 12+ months adds Pre-EMI and rent burden. Disabled for LAP.",
    key=f"delay_{state_key}",
)

st.sidebar.caption("Macro Shocks")
roi_spike_bps = st.sidebar.slider(
    "Interest Rate Spike (bps)",
    min_value=0,
    max_value=300,
    value=0,
    step=25,
    help="Simulates floating-rate repo hikes (100 bps = +1.00% ROI).",
    key=f"roi_bps_{state_key}",
)
default_max_tenor = 15 if is_lap else 25
max_tenor_cap_yrs = st.sidebar.slider(
    "Max Tenor Cap (Years)",
    min_value=5,
    max_value=30,
    value=default_max_tenor,
    step=1,
    help="Compresses loan repayment tenure.",
    key=f"tenor_cap_{state_key}",
)
inflow_drop_pct = st.sidebar.slider(
    "Business Inflow Drop (%)",
    min_value=0,
    max_value=40,
    value=0,
    step=5,
    help="Simulates cashflow compression for self-employed / LAP borrowers.",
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
    st.sidebar.info("Stress override or product switch active.")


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
accent_cls = (
    "accent-green"
    if final_out["decision_color"] == "green"
    else ("accent-amber" if final_out["decision_color"] == "orange" else "accent-red")
)

base_m = pipeline_out["baseline_metrics"]
stress_m = pipeline_out["stressed_metrics"]
rbi_comp = pipeline_out["rbi_nhb_compliance"]
trimmed = stress_m["loan_trim_triggered"] and decision != "INSTANT REJECT"
is_rejected = decision == "INSTANT REJECT"

if is_rejected:
    banner_summary = final_out["primary_reasons"][0]
elif trimmed and stress_m["risk_premium_bps"] > 0:
    banner_summary = (
        f"Risk-priced (+{stress_m['risk_premium_bps']} bps to {stress_m['roi']:.2f}%) and "
        f"auto-trimmed from ₹{stress_m['requested_loan']:,.0f} to ₹{stress_m['viable_loan']:,.0f} "
        f"to stay within {product_mode} LTV and FOIR caps."
    )
elif trimmed:
    banner_summary = (
        f"Loan auto-trimmed from ₹{stress_m['requested_loan']:,.0f} to ₹{stress_m['viable_loan']:,.0f} "
        f"(LTV {stress_m['ltv']:.1f}%, FOIR {stress_m['foir']:.1f}%) to meet {product_mode} limits."
    )
elif stress_m["risk_premium_bps"] > 0:
    banner_summary = (
        f"Approved with +{stress_m['risk_premium_bps']} bps risk spread ({stress_m['roi']:.2f}% ROI); "
        f"re-verified EMI ₹{stress_m['emi']:,.0f}/mo within {stress_m['max_foir_cap']:.0f}% FOIR cap."
    )
else:
    banner_summary = "All policy, fraud, collateral, and risk-score checks passed for straight-through approval."

st.markdown(
    f"""
    <div class="decision-card {accent_cls}">
        <div>
            <div class="decision-eyebrow">
                Underwriting Outcome &nbsp;·&nbsp; {html.escape(short_name)} &nbsp;·&nbsp; {product_mode} Policy
            </div>
            <div class="decision-heading">{html.escape(decision.title().replace("Roi", "ROI"))}</div>
            <div class="decision-reason">{html.escape(banner_summary)}</div>
        </div>
        <div class="decision-score-box">
            <div class="score-num">{risk_out['calibrated_score']} <span>/ 900</span></div>
            <div class="score-meta">
                Est. PD: {risk_out['probability_of_default_pct']}% &nbsp;·&nbsp; RWA: {rbi_comp['rwa_capital_weight_pct']}<br>
                API: {pipeline_out['total_api_latency_ms']}ms &nbsp;·&nbsp; Compute: {compute_ms}ms
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# COMPACT PRICING & LOAN TRIM STRIPS + 4 KPI METRIC CARDS
# ==============================================================================
if stress_m["risk_premium_bps"] > 0 and not is_rejected:
    triggers_clean = ", ".join(stress_m["pricing_triggers"])
    st.markdown(
        f"""
        <div class="note-strip note-blue">
            <div class="note-title">Risk-Based Pricing Applied (+{stress_m['risk_premium_pct']:.2f}% / +{stress_m['risk_premium_bps']} bps)</div>
            Triggers: {html.escape(triggers_clean)} &nbsp;·&nbsp;
            Rate adjusted from {base_m['roi']:.2f}% to <strong>{stress_m['roi']:.2f}%</strong> &nbsp;·&nbsp;
            Recalculated EMI: <strong>₹{stress_m['emi']:,.0f}/mo</strong> (FOIR {stress_m['foir']:.1f}%)
        </div>
        """,
        unsafe_allow_html=True,
    )

if trimmed:
    st.markdown(
        f"""
        <div class="note-strip note-amber">
            <div class="note-title">Automated Loan Trim Counter-Offer ({product_mode} Cap Guardrail)</div>
            Requested <strong>₹{stress_m['requested_loan']:,.0f}</strong> breached caps
            (Raw LTV {stress_m['raw_ltv']:.1f}% vs {stress_m['statutory_ltv_cap']:.0f}% cap,
            Raw FOIR {stress_m['raw_foir']:.1f}% vs {stress_m['max_foir_cap']:.0f}% cap) &nbsp;·&nbsp;
            Downsized by <strong>₹{stress_m['loan_trim_shortfall']:,.0f}</strong> to
            <strong>₹{stress_m['viable_loan']:,.0f}</strong>
            (Final LTV {stress_m['ltv']:.1f}%, FOIR {stress_m['foir']:.1f}%)
        </div>
        """,
        unsafe_allow_html=True,
    )

prefix_lbl = "Post-Trim" if trimmed else "Stressed"
col1, col2, col3, col4 = st.columns(4)

with col1:
    foir_ok = stress_m["foir"] <= stress_m["max_foir_cap"]
    st.metric(
        label=f"{prefix_lbl} FOIR (Cap {stress_m['max_foir_cap']:.0f}%)",
        value=f"{stress_m['foir']:.1f}%",
        delta=f"Trimmed from {stress_m['raw_foir']:.1f}%" if trimmed else ("Within policy" if foir_ok else "Breached cap"),
        delta_color="off" if trimmed else ("normal" if foir_ok else "inverse"),
    )

with col2:
    ltv_ok = stress_m["ltv"] <= stress_m["statutory_ltv_cap"]
    st.metric(
        label=f"{prefix_lbl} LTV (Cap {stress_m['statutory_ltv_cap']:.0f}%)",
        value=f"{stress_m['ltv']:.1f}%",
        delta=f"Trimmed from {stress_m['raw_ltv']:.1f}%" if trimmed else ("Within cap" if ltv_ok else "Breached cap"),
        delta_color="off" if trimmed else ("normal" if ltv_ok else "inverse"),
    )

with col3:
    st.metric(
        label=f"Viable Sanction ({stress_m['tenor']}Y @ {stress_m['roi']:.2f}%)",
        value="₹0" if is_rejected else f"₹{stress_m['viable_loan']:,.0f}",
        delta=(
            f"Declined (Req EMI ₹{stress_m['raw_emi']:,.0f})"
            if is_rejected
            else (
                f"EMI ₹{stress_m['emi']:,.0f} (-₹{stress_m['loan_trim_shortfall'] / 100000:.1f}L)"
                if trimmed
                else f"EMI ₹{stress_m['emi']:,.0f}/mo"
            )
        ),
        delta_color="inverse" if is_rejected else "off",
    )

with col4:
    tri = pipeline_out["triangulation"]
    st.metric(
        label="Data Triangulation Confidence",
        value=f"{tri['data_confidence_score']:.1f}%",
        delta=f"Var {tri['income_variance_pct']:.1f}% · DSCR {stress_m['dscr']:.2f}x",
        delta_color="off" if tri["income_variance_pct"] <= 10.0 else "inverse",
    )


# ==============================================================================
# 4 PROPORTIONATELY DIVIDED FULL-WIDTH TABS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Pipeline & Data",
    "2. Risk & TreeSHAP",
    "3. Fraud & PDF Lab",
    "4. Compliance & Audit",
])

# Shared checkpoint flags used across Tabs 1 and 4
cp1_ok = tri["data_confidence_score"] >= 80.0
cp2_ok = (stress_m["foir"] <= stress_m["max_foir_cap"]) and (stress_m["ltv"] <= stress_m["statutory_ltv_cap"])
cp3_ok = (
    (not raw_profile["aa_cashflow_api"]["circular_txn_flag"])
    and (not raw_profile["kyc_aml_api"]["aml_sanction_hit"])
    and (tri["income_variance_pct"] <= 20.0)
)
cp4_ok = risk_out["calibrated_score"] >= 600
cp5_ok = (not raw_profile["property_cersai_api"]["existing_lien_found"]) and (not pipeline_out["doc_forensics"]["tamper_detected"])
cp6_ok = stress_m["ltv"] <= stress_m["statutory_ltv_cap"]


# ------------------------------------------------------------------------------
# TAB 1: 8-POINT PIPELINE FLOW & INCOME TRIANGULATION
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("8-Checkpoint Pipeline Status")

    if is_rejected:
        cp7_badge, cp7_tone = "REJECTED", "red"
    elif "TRIMMED" in decision:
        cp7_badge, cp7_tone = "REFER (TRIMMED)", "amber"
    elif "REFER" in decision:
        cp7_badge, cp7_tone = "REFER", "amber"
    elif "RISK PREMIUM" in decision:
        cp7_badge, cp7_tone = "APPROVED (+ROI)", "green"
    else:
        cp7_badge, cp7_tone = "APPROVED", "green"

    checkpoints_summary = [
        ("1. Data Sources", "PASS" if cp1_ok else "VARIANCE", "green" if cp1_ok else "amber",
         f"6 endpoints ({pipeline_out['total_api_latency_ms']}ms) · Conf {tri['data_confidence_score']}%"),
        ("2. Eligibility & Policy", "PASS" if cp2_ok else "BREACH", "green" if cp2_ok else "red",
         f"{product_mode} · FOIR {stress_m['foir']}% · LTV {stress_m['ltv']}%"),
        ("3. Fraud & KYC/AML", "PASS" if cp3_ok else "FRAUD HIT", "green" if cp3_ok else "red",
         f"CKYC {raw_profile['kyc_aml_api']['name_match_score']}% · Circular: {raw_profile['aa_cashflow_api']['circular_txn_flag']}"),
        ("4. Risk Scoring", "PRIME" if risk_out["calibrated_score"] >= 750 else ("REFER" if cp4_ok else "HIGH RISK"),
         "green" if risk_out["calibrated_score"] >= 750 else ("amber" if cp4_ok else "red"),
         f"Score {risk_out['calibrated_score']}/900 · PD {risk_out['probability_of_default_pct']}%"),
        ("5. Documents & Property", "PASS" if cp5_ok else "KNOCKOUT", "green" if cp5_ok else "red",
         f"CERSAI Lien: {raw_profile['property_cersai_api']['existing_lien_found']} · PDF Valid: {not pipeline_out['doc_forensics']['tamper_detected']}"),
        ("6. Compliance Checks", "PASS" if cp6_ok else "LTV FAIL", "green" if cp6_ok else "red",
         f"Cap {stress_m['statutory_ltv_cap']}% · RWA {rbi_comp['rwa_capital_weight_pct']} · KFS Ready"),
        ("7. Instant Decisioning", cp7_badge, cp7_tone,
         f"Engine status: {pipeline_out['rule_engine_status']}"),
        ("8. Explainability & Audit", "AUDIT-READY", "green",
         f"TreeSHAP · SHA {final_out['audit_packet']['sha256_payload_signature'][:10]}..."),
    ]

    for row_start in (0, 4):
        cols = st.columns(4)
        for i in range(4):
            title, badge, tone, desc = checkpoints_summary[row_start + i]
            with cols[i]:
                st.markdown(
                    f"""
                    <div class="cp-card">
                        <div class="cp-title">{html.escape(title)}</div>
                        <div class="status-badge badge-{tone}">{html.escape(badge)}</div>
                        <div class="cp-desc">{html.escape(desc)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("---")
    left_t1, right_t1 = st.columns([1.05, 1.15])

    with left_t1:
        st.markdown("#### Multi-Source Income Triangulation")
        tri_df = pd.DataFrame({
            "Source": [
                "Applicant Declared",
                "Sahamati AA (Bank)",
                "EPFO Implied Pay",
                "Form 26AS (TDS)",
                "Post-Shock Effective",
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
                marker_color=["#3b82f6", "#10b981", "#10b981", "#10b981", "#f59e0b"],
            )
        )
        fig_tri.update_layout(
            height=290,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Monthly Income (₹)",
            yaxis=dict(autorange="reversed"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_tri, use_container_width=True)

    with right_t1:
        st.markdown("#### Baseline vs. Post-Shock Sensitivity")
        comp_df = pd.DataFrame({
            "Metric": [
                "Effective Income",
                "Accepted Property Value",
                "Applicable ROI",
                "Loan Tenor",
                "Monthly EMI",
                "FOIR (Debt / Income)",
                "LTV (Loan / Value)",
            ],
            "Baseline": [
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

    with st.expander("Simulated Endpoint Latencies & Raw Profile JSON (6 Endpoints)"):
        api_col1, api_col2 = st.columns([1, 2])
        with api_col1:
            st.markdown("**Configured Endpoint Latencies**")
            lat_df = pd.DataFrame(
                list(pipeline_out["api_latencies_ms"].items()),
                columns=["Endpoint", "Latency (ms)"],
            )
            st.dataframe(lat_df, use_container_width=True, hide_index=True)
        with api_col2:
            st.markdown("**Profile Input Payload**")
            st.json(raw_profile)


# ------------------------------------------------------------------------------
# TAB 2: RISK SCORECARD & TREESHAP EXPLAINABILITY
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Credit Risk Scorecard — XGBoost & Local TreeSHAP")

    shap_col, pillar_col = st.columns([1.35, 1])

    with shap_col:
        st.markdown("#### Local TreeSHAP Waterfall")
        st.caption(
            f"Point contributions from Base Portfolio Score ({risk_out['base_score']}) "
            f"to Final Calibrated Score ({risk_out['calibrated_score']}/900)."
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
                connector={"line": {"color": "#64748b"}},
                increasing={"marker": {"color": "#10b981"}},
                decreasing={"marker": {"color": "#ef4444"}},
                totals={"marker": {"color": "#3b82f6"}},
            )
        )
        fig_shap.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=25, b=85),
            xaxis=dict(tickangle=-28),
            yaxis=dict(title="Internal Risk Score (300–900)", range=[250, 960]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    with pillar_col:
        st.markdown("#### 4-Pillar Heuristic Indicators")
        for pillar_name, p_score in risk_out["pillar_scores"].items():
            st.markdown(f"**{pillar_name}** — {p_score} / 100")
            st.progress(int(p_score))

        st.markdown("---")
        st.markdown("#### Global SHAP Feature Impact")
        st.caption("Mean absolute point impact across the 150-row reference set:")
        glob_df = pd.DataFrame(
            list(risk_out["global_shap_dict"].items()),
            columns=["Feature", "Mean Impact (Pts)"],
        ).sort_values("Mean Impact (Pts)", ascending=True)

        fig_glob = go.Figure(
            go.Bar(
                x=glob_df["Mean Impact (Pts)"],
                y=glob_df["Feature"],
                orientation="h",
                marker_color="#6366f1",
                text=[f"{v:.1f} pts" for v in glob_df["Mean Impact (Pts)"]],
                textposition="auto",
            )
        )
        fig_glob.update_layout(
            height=230,
            margin=dict(l=10, r=10, t=5, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_glob, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 3: FRAUD FORENSICS, PROPERTY & LIVE PDF SANDBOX (SEMANTIC COLOR PILLS)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("KYC/AML, Cashflow Forensics & Collateral Checks")

    f_col1, f_col2 = st.columns(2)

    with f_col1:
        st.markdown("#### KYC/AML & Bank Cashflow Forensics")
        kyc = raw_profile["kyc_aml_api"]
        aa = raw_profile["aa_cashflow_api"]
        bounces = int(aa["ecs_bounces_last_6m"])

        if bounces == 0:
            bounce_lbl, bounce_tone = "0 Bounces", "green"
        elif bounces == 1:
            bounce_lbl, bounce_tone = "1 Bounce", "amber"
        else:
            bounce_lbl, bounce_tone = f"{bounces} Bounces", "red"

        forensic_rows = [
            ("Pass" if kyc["aadhaar_linked"] else "Fail", "green" if kyc["aadhaar_linked"] else "red",
             "CKYC & PAN-Aadhaar", f"{kyc['ckyc_id']} ({kyc['pan_number']})"),
            ("Clear" if not kyc["aml_sanction_hit"] else "Hit", "green" if not kyc["aml_sanction_hit"] else "red",
             "AML & PEP Screening", f"Name Match: {kyc['name_match_score']}%"),
            ("Clean" if not aa["circular_txn_flag"] else "Fraud Flag", "green" if not aa["circular_txn_flag"] else "red",
             "Circular Transactions", "12M Credit/Debit Loop Check"),
            ("Normal" if aa["salary_spike_pct"] <= 30 else "Spike Flag", "green" if aa["salary_spike_pct"] <= 30 else "amber",
             "Cashflow Spike", f"3M vs 12M Avg: +{aa['salary_spike_pct']}%"),
            (bounce_lbl, bounce_tone,
             "ECS Bounces (6M)", f"{bounces} bounce(s) in trailing 6M"),
            ("None" if shocks["hidden_debt_emi"] == 0 else "Detected", "green" if shocks["hidden_debt_emi"] == 0 else "amber",
             "Undeclared Debt", f"₹{shocks['hidden_debt_emi']:,.0f}/mo"),
        ]
        render_status_table(forensic_rows, ["Status", "Forensic Check", "Details"])

    with f_col2:
        st.markdown("#### CERSAI Collateral & Dual Valuation")
        prop = raw_profile["property_cersai_api"]
        vdoc = raw_profile["valuation_doc_api"]
        age_ok = prop["residual_age_years"] >= stress_m["tenor"] + 5
        val_aligned = stress_m["val_inflation_pct"] <= 20

        prop_rows = [
            ("Clear" if not prop["existing_lien_found"] else "Lien Hit", "green" if not prop["existing_lien_found"] else "red",
             "CERSAI Lien Search", f"{prop['encumbrance_lender']}"),
            ("Verified" if prop["rera_registered"] else "Unregistered", "green" if prop["rera_registered"] else "red",
             "RERA Registration", f"{prop['rera_id']} ({prop['property_stage']})"),
            ("Recorded", "neutral",
             "Valuation 1 (Internal)", f"₹{vdoc['valuation_1_internal']:,.0f}"),
            ("Dual Val" if rbi_comp["requires_dual_valuation"] else "Single Val", "neutral",
             "Valuation 2 (External)", f"₹{vdoc['valuation_2_external']:,.0f}"),
            ("Aligned" if val_aligned else f"+{stress_m['val_inflation_pct']}%", "green" if val_aligned else "amber",
             "NHB RESIDEX Benchmark", f"₹{vdoc['residex_circle_benchmark']:,.0f} (Declared: ₹{vdoc['declared_property_value']:,.0f})"),
            ("Pass" if age_ok else "Breach", "green" if age_ok else "red",
             "Residual Property Age", f"{prop['residual_age_years']}Y age vs {stress_m['tenor']}Y tenor"),
        ]
        render_status_table(prop_rows, ["Status", "Property Check", "Details"])

    st.markdown("---")
    st.markdown("#### PDF Metadata & Text Inspection Sandbox")

    doc_res = pipeline_out["doc_forensics"]
    d_col1, d_col2 = st.columns([1.2, 1])

    with d_col1:
        if doc_res["tamper_detected"]:
            st.error(
                f"**Document Tampering Detected**\n\n"
                f"- **Source:** {doc_res['source']}\n"
                f"- **Creator / Producer:** {doc_res['creator_tool']}\n"
                f"- **CreationDate == ModDate:** {doc_res['date_match']}\n"
                f"- **Verdict:** {doc_res['status']}"
            )
        else:
            st.success(
                f"**Document Metadata Passed**\n\n"
                f"- **Source:** {doc_res['source']}\n"
                f"- **Creator / Producer:** {doc_res['creator_tool']}\n"
                f"- **CreationDate == ModDate:** {doc_res['date_match']}\n"
                f"- **PAN Check:** {doc_res['pan_verified_in_doc']}"
            )

    with d_col2:
        st.file_uploader(
            "Upload a PDF (Payslip / Sale Deed) to test live pypdf metadata checks",
            type=["pdf"],
            key="live_pdf_uploader",
            help="Leave empty to use the applicant profile payload, or upload a file from data/sample_docs/.",
        )


# ------------------------------------------------------------------------------
# TAB 4: RBI/NHB COMPLIANCE, AUTO-KFS & AUDIT PACKET
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Compliance Guardrails, Key Facts Statement & Audit Packet")

    comp_col1, comp_col2 = st.columns([1, 1])

    with comp_col1:
        st.markdown("#### Key Facts Statement (KFS)")
        kfs = rbi_comp["kfs_statement"]
        st.markdown(
            f"""
            <div class="kfs-box">
                <h4>KEY FACTS STATEMENT &nbsp;·&nbsp; {html.escape(kfs['kfs_reference_id'])}</h4>
                <p><b>1. Product &amp; Sanction:</b> {html.escape(kfs['loan_product'])} — {html.escape(kfs['sanctioned_principal'])}</p>
                <p><b>2. Interest Rate (ROI):</b> {html.escape(kfs['base_interest_rate_roi'])}</p>
                <p style="color:#34d399;"><b>3. Estimated All-In APR:</b> {html.escape(kfs['all_in_apr_pct'])}</p>
                <p><b>4. Upfront Fees:</b> {html.escape(kfs['upfront_fee_breakdown'])}</p>
                <p><b>5. Monthly EMI:</b> {html.escape(kfs['monthly_emi'])}</p>
                <p><b>6. Penal Charge Policy:</b> {html.escape(kfs['penal_charge_policy'])}</p>
                <p><b>7. Foreclosure Policy:</b> {html.escape(kfs['foreclosure_policy'])}</p>
                <p><b>8. Deed Release SLA:</b> {html.escape(kfs['document_release_sla'])}</p>
                <p><b>9. Disbursement Control:</b> {html.escape(rbi_comp['disbursement_guardrail'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Bilingual Borrower Notice (English & Hindi)")
        vn = final_out["vernacular_notice"]
        st.info(
            f"**{vn['notice_type']}**\n\n"
            f"- **English:** {vn['english_reason']}\n"
            f"- **हिन्दी:** {vn['hindi_vernacular']}"
        )

    with comp_col2:
        st.markdown("#### Governance & SHA-256 Audit Packet")
        audit_pkt = final_out["audit_packet"]

        st.markdown(
            f"""
            <div class="digest-box">
                <div class="digest-row"><span class="digest-key">SHA-256 Digest</span><span class="digest-val">{html.escape(audit_pkt['sha256_payload_signature'])}</span></div>
                <div class="digest-row"><span class="digest-key">Timestamp UTC</span><span class="digest-val">{html.escape(audit_pkt['audit_timestamp_utc'])}</span></div>
                <div class="digest-row"><span class="digest-key">Model Version</span><span class="digest-val">{html.escape(audit_pkt['layer_2_model_risk_mrmf']['model_version'])}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        layer3_ok = cp6_ok and (not raw_profile["property_cersai_api"]["existing_lien_found"])
        audit_rows = [
            ("Pass", "green", "Layer 1: IS Audit (IT GRC)", "Consented DPI · Zero Device Harvest · SHA-256 Signed"),
            ("Pass", "green", "Layer 2: Model Risk (MRMF)", "TreeSHAP XAI · 0 Proxy Bias · RBAP & Auto-Trim"),
            ("Pass" if layer3_ok else "Alert", "green" if layer3_ok else "red",
             "Layer 3: SBR & FPC Audit", f"LTV {stress_m['ltv']}% vs {stress_m['statutory_ltv_cap']}% Cap · KFS APR · CERSAI"),
        ]
        render_status_table(audit_rows, ["Status", "Audit Section", "Summary"])

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="Audit Packet (JSON)",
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
                label="KFS & Notice (TXT)",
                data=kfs_text.encode("utf-8"),
                file_name=f"KFS_Decision_{selected_app_id}.txt",
                mime="text/plain",
                use_container_width=True,
            )