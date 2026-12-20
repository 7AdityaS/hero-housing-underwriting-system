# Hero Housing Finance — Automated Mortgage Underwriting System (HL & LAP)

**i-Hack, E-Cell IIT Bombay — Hero Housing Fintech Challenge (Problem Statement 2)**

- **Live Prototype (Streamlit):** <PASTE_STREAMLIT_URL_HERE>
- **Interactive Architecture Diagram:** https://resilient-halva-16f94a.netlify.app/

## Overview
An end-to-end Python 3.11 underwriting system prototype for **Home Loans (HL)** and **Loan Against Property (LAP)** covering all 8 required problem statement checkpoints. It pairs a deterministic policy, forensics, and risk-pricing module (`engine/underwriting_core.py`) with a calibrated XGBoost + TreeSHAP scoring layer (`engine/risk_scorer.py`) inside a Streamlit command center (`app.py`).

## Key Capabilities
- **Simulated 6-API DPI Ingestion & Triangulation:** Loads structured local applicant profiles (`data/applicant_profiles.json`) simulating CKYC/AML, CIBIL, Sahamati AA, EPFO/GSTN/26AS, CERSAI, and NHB RESIDEX (112 ms max configured latency). Flags >25% absolute variance between declared income and the mean of AA, EPFO, and Form 26AS values as an income-inflation knockout.
- **Dynamic HL vs. LAP Rulebook & Dual Valuation:** Enforces NHB LTV slabs for HL (90% <= ₹30L, 80% ₹30L–75L, 75% > ₹75L; 25Y max tenor; 50%/60% FOIR cap) and swaps dynamically to LAP rules (60% LTV cap, +250 bps ROI spread, 15Y max tenor, DSCR check, blocks under-construction properties). Applies the lower of two valuations for requested loans > ₹50L.
- **Risk-Based Auto-Pricing (RBAP) & Automated Loan Trim:** Stacks minor risk spreads (+50/+25 bps) on clean files and re-verifies FOIR instead of escalating to manual review. When LTV or FOIR caps are breached without a hard knockout, computes the maximum viable principal via LTV cap and inverse amortization (rounded down to ₹10,000; knockout if < ₹5L).
- **Document Forensics (`pypdf`):** Extracts embedded text and inspects PDF metadata (`/Creator`, `/Producer`, `/CreationDate != /ModDate`) to flag edited uploads (sample clean & tampered PDFs included in `data/sample_docs/`).
- **Explainable ML Scorecard (XGBoost + TreeSHAP):** Trained on 10,000 synthetic examples across 8 pure financial/behavioral features (0 demographic attributes). Scales TreeSHAP contributions around a Base Score of 680 (clipped to 300–900), computes a score-based PD curve, and displays local waterfall + global background SHAP plots alongside 4 heuristic pillar indicators.
- **Compliance, Bilingual Notices & Audit Export:** Generates configured Key Facts Statements (KFS) with All-In APR estimates, RWA weights, English + Hindi notices, and a downloadable JSON audit packet with a SHA-256 payload digest.

## Project Structure
```text
├── app.py                        # Streamlit command center UI & 7 live stress sliders
├── train_model.py                # Synthetic dataset generator (10k rows) & XGBoost trainer
├── generate_sample_pdfs.py       # Generates clean & tampered sample PDFs for Tab 3
├── engine/
│   ├── underwriting_core.py      # Triangulation, HL/LAP policy, RBAP, Auto-Trim, KFS & SHA-256 audit
│   └── risk_scorer.py            # XGBoost inference, TreeSHAP waterfall/global plots & PD curve
├── data/
│   ├── applicant_profiles.json   # 4 pre-loaded demo archetypes (APP_001 to APP_004)
│   └── sample_docs/              # Sample PDFs (genuine_sale_deed.pdf & tampered_payslip.pdf)
└── models/
    ├── xgb_underwriter.json      # Saved XGBoost model
    └── shap_background.npy       # 150-row TreeSHAP reference set