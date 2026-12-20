# Hero Housing Finance — Automated Mortgage Underwriting System (HL & LAP)

**i-Hack, E-Cell IIT Bombay — Hero Housing Fintech Challenge (Problem Statement 2)**

- **Live Prototype (Streamlit):** https://hero-housing-underwriting-system-7jkbbzzdctgjx8uawh9dx5.streamlit.app/
- **Interactive Architecture Diagram:** https://resilient-halva-16f94a.netlify.app/

## Overview
An end-to-end Python 3.11 underwriting prototype for **Home Loans (HL)** and **Loan Against Property (LAP)** covering all 8 required problem statement checkpoints. It pairs a deterministic policy, forensics, and risk-pricing module (`engine/underwriting_core.py`) with a calibrated XGBoost + TreeSHAP scoring layer (`engine/risk_scorer.py`) inside a Streamlit underwriting workbench (`app.py`).

## Quick Demo Guide (Pre-Loaded Test Profiles)
Select any profile in the left sidebar and toggle between **Home Loan (HL)** and **Loan Against Property (LAP)** or adjust the 7 live stress sliders:

| Profile | Home Loan (HL) Outcome | LAP Outcome | Key Capability Demonstrated |
| :--- | :--- | :--- | :--- |
| **APP_001** (Rohan Sharma, ₹45L) | **Instant Approve** — ₹45.0L (8.90% ROI, 73.8% LTV, Score 780) | **Refer (Auto-Trimmed)** — Trimmed to ₹36.6L (11.40% ROI, 60.0% LTV) | Straight-through approval & LTV-driven Loan Trim |
| **APP_002** (Mehta Enterprises, ₹60L) | **Auto-Approved w/ Risk Premium** — ₹60.0L (+75 bps → 9.85% ROI) | **Refer (Auto-Trimmed & Risk Premium)** — ₹54.6L (12.35% ROI, Score 695) | Stacking RBAP loop & combined Pricing + FOIR Trim |
| **APP_003** (Vikram Desai, ₹48L) | **Instant Reject** (Score 582) | **Instant Reject** (Score 582) | 50% income inflation, circular txns & `pypdf` tamper flag |
| **APP_004** (Anita Nair, ₹65L) | **Instant Reject** (Score 785) | **Instant Reject** (Score 785) | Active HDFC mortgage lien caught on CERSAI check |

## Key Capabilities
- **Simulated 6-API DPI Ingestion & Triangulation:** Loads structured local applicant profiles (`data/applicant_profiles.json`) simulating CKYC/AML, CIBIL, Sahamati AA, EPFO/GSTN/26AS, CERSAI, and NHB RESIDEX (112 ms max configured latency). Flags >25% absolute variance between declared income and the mean of AA, EPFO, and Form 26AS values as an income-inflation knockout.
- **Dynamic HL vs. LAP Rulebook & Dual Valuation:** Enforces NHB LTV slabs for HL (90% ≤ ₹30L, 80% ₹30L–75L, 75% > ₹75L; 25Y max tenor; 50%/60% FOIR cap) and swaps dynamically to LAP rules (60% LTV cap, +250 bps ROI spread, 15Y max tenor, DSCR check, blocks under-construction properties). Applies the lower of two valuations for requested loans > ₹50L.
- **Risk-Based Auto-Pricing (RBAP) & Automated Loan Trim:** Stacks minor risk spreads (+50/+25 bps) on clean files and re-verifies FOIR instead of escalating to manual review. When LTV or FOIR caps are breached without a hard knockout, computes the maximum viable principal via LTV cap and inverse amortization (rounded down to ₹10,000; knockout if < ₹5L).
- **Document Forensics (`pypdf`):** Extracts embedded text and inspects PDF metadata (`/Creator`, `/Producer`, `/CreationDate != /ModDate`) to flag edited uploads (clean & tampered sample PDFs included in `data/sample_docs/`).
- **Explainable ML Scorecard (XGBoost + TreeSHAP):** Trained on 10,000 synthetic examples across 8 pure financial/behavioral features (0 demographic attributes). Scales TreeSHAP contributions around a Base Score of 680 (clipped to 300–900), computes a score-based PD curve, and displays local waterfall + global background SHAP plots alongside 4 heuristic pillar indicators.
- **Compliance, Bilingual Notices & Audit Export:** Generates configured Key Facts Statements (KFS) with All-In APR estimates, RWA weights, English + Hindi notices, and a downloadable JSON audit packet with a SHA-256 payload digest.

## Project Structure
```text
├── app.py                      # Streamlit workbench UI & 7 stress sliders
├── train_model.py              # 10k synthetic data & XGBoost trainer
├── requirements.txt            # Python 3.11 dependencies
├── .gitignore                  # Excludes drafts, caches & scratch files
├── engine/
│   ├── underwriting_core.py    # HL/LAP rules, RBAP, Auto-Trim, KFS & hash
│   └── risk_scorer.py          # XGBoost scoring, TreeSHAP & PD curve
├── data/
│   ├── applicant_profiles.json # 4 pre-loaded test cases (APP_001–APP_004)
│   └── sample_docs/            # Clean & tampered sample PDFs for Tab 3
├── models/
│   ├── xgb_underwriter.json    # Saved XGBoost classifier
│   └── shap_background.npy     # 150-row TreeSHAP reference set
└── scripts/
    └── generate_sample_pdfs.py # Regenerates sample PDFs (run from root)
```

## Run Locally (Python 3.11)
```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional — regenerate the clean and tampered sample PDFs in `data/sample_docs/` from the project root:
```bash
python scripts/generate_sample_pdfs.py
```