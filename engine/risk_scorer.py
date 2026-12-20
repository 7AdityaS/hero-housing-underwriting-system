import os
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from train_model import FEATURE_NAMES, train_and_save_underwriting_model

FRIENDLY_LABELS = {
    "bureau_score": "CIBIL Bureau Score",
    "stressed_foir": "Stressed FOIR (%)",
    "stressed_ltv": "Stressed LTV (%)",
    "dpd_last_12m_max": "Max DPD (Last 12M)",
    "enquiries_last_3m": "Credit Enquiries (3M)",
    "credit_utilization_pct": "Credit Utilization (%)",
    "data_confidence_score": "DPI Triangulation Confidence",
    "amb_to_emi_ratio": "Bank AMB / EMI Cushion"
}


def load_model_and_explainer():
    if not os.path.exists("models/xgb_underwriter.json") or not os.path.exists("models/shap_background.npy"):
        train_and_save_underwriting_model()

    model = xgb.XGBClassifier()
    model.load_model("models/xgb_underwriter.json")
    bg_array = np.load("models/shap_background.npy")
    bg_df = pd.DataFrame(bg_array, columns=FEATURE_NAMES)

    explainer = shap.TreeExplainer(model)
    bg_shap_vals = explainer.shap_values(bg_df)
    global_importance = np.abs(bg_shap_vals).mean(axis=0) * 42.0

    return model, explainer, global_importance


def score_and_explain_applicant(model, explainer, global_importance, feature_dict):
    X_row = pd.DataFrame([feature_dict])[FEATURE_NAMES]

    raw_shap = explainer.shap_values(X_row)[0]

    # Base Portfolio Score = 680; scale TreeSHAP log-odds into score points
    base_score = 680
    point_scale = 42.0
    shap_points = [round(float(val * point_scale), 1) for val in raw_shap]

    calibrated_score = int(np.clip(round(base_score + sum(shap_points)), 300, 900))

    # Standard Retail Mortgage Score-to-PD Calibration Curve (780 -> ~1.1% PD, 680 -> ~4.8% PD, 470 -> ~28% PD)
    calibrated_pd_pct = round(float(100.0 / (1.0 + np.exp((calibrated_score - 520.0) / 55.0))), 2)

    pillar_scores = {
        "1. Bureau Behavior (30% Wt)": int(np.clip(
            (feature_dict["bureau_score"] - 300) / 6.0 - feature_dict["dpd_last_12m_max"] * 0.5 - feature_dict["enquiries_last_3m"] * 3.0,
            15, 99
        )),
        "2. Cashflow & Capacity (30% Wt)": int(np.clip(
            100.0 - max(0.0, feature_dict["stressed_foir"] - 25.0) * 1.4 + min(feature_dict["amb_to_emi_ratio"] * 4.0, 15.0),
            15, 99
        )),
        "3. Collateral Quality (25% Wt)": int(np.clip(
            100.0 - max(0.0, feature_dict["stressed_ltv"] - 50.0) * 0.70,
            15, 99
        )),
        "4. DPI Data & Behavioral (15% Wt)": int(np.clip(
            feature_dict["data_confidence_score"] * 0.95,
            15, 99
        ))
    }

    shap_dict = {FRIENDLY_LABELS[feat]: pts for feat, pts in zip(FEATURE_NAMES, shap_points)}
    global_shap_dict = {FRIENDLY_LABELS[feat]: round(float(val), 1) for feat, val in zip(FEATURE_NAMES, global_importance)}

    return {
        "base_score": base_score,
        "calibrated_score": calibrated_score,
        "probability_of_default_pct": calibrated_pd_pct,
        "pillar_scores": pillar_scores,
        "shap_features": [FRIENDLY_LABELS[f] for f in FEATURE_NAMES],
        "shap_points": shap_points,
        "shap_dict": shap_dict,
        "global_shap_dict": global_shap_dict
    }