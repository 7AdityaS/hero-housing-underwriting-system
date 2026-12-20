import os
import numpy as np
import pandas as pd
import xgboost as xgb

FEATURE_NAMES = [
    "bureau_score",
    "stressed_foir",
    "stressed_ltv",
    "dpd_last_12m_max",
    "enquiries_last_3m",
    "credit_utilization_pct",
    "data_confidence_score",
    "amb_to_emi_ratio"
]


def train_and_save_underwriting_model():
    os.makedirs("models", exist_ok=True)
    np.random.seed(42)
    n = 10000

    df = pd.DataFrame({
        "bureau_score": np.random.randint(520, 860, n).astype(float),
        "stressed_foir": np.random.uniform(20.0, 85.0, n),
        "stressed_ltv": np.random.uniform(30.0, 92.0, n),
        "dpd_last_12m_max": np.random.choice([0.0, 0.0, 0.0, 15.0, 30.0, 60.0, 90.0], n),
        "enquiries_last_3m": np.random.randint(0, 8, n).astype(float),
        "credit_utilization_pct": np.random.uniform(5.0, 90.0, n),
        "data_confidence_score": np.random.uniform(40.0, 100.0, n),
        "amb_to_emi_ratio": np.random.uniform(0.2, 6.0, n)
    })

    # Calibrated Mortgage Log-Odds (Smooth probability curve, not 0% or 99% extremes)
    logit = (
        1.15
        + (df["bureau_score"] - 680.0) * 0.014
        - (df["stressed_foir"] - 50.0) * 0.042
        - (df["stressed_ltv"] - 70.0) * 0.028
        - df["dpd_last_12m_max"] * 0.038
        - df["enquiries_last_3m"] * 0.14
        - (df["credit_utilization_pct"] - 45.0) * 0.018
        + (df["data_confidence_score"] - 80.0) * 0.032
        + (df["amb_to_emi_ratio"] - 1.5) * 0.25
    )
    prob_good = 1.0 / (1.0 + np.exp(-logit))
    y = (np.random.uniform(0, 1, n) < prob_good).astype(int)

    model = xgb.XGBClassifier(
        n_estimators=65,
        max_depth=3,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42
    )
    model.fit(df[FEATURE_NAMES], y)

    model.save_model("models/xgb_underwriter.json")
    np.save("models/shap_background.npy", df[FEATURE_NAMES].iloc[:150].to_numpy())
    print("✅ Re-calibrated models/xgb_underwriter.json and models/shap_background.npy!")


if __name__ == "__main__":
    train_and_save_underwriting_model()