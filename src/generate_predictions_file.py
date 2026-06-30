"""
generate_predictions_file.py
============================
Sales Prediction using Machine Learning

Purpose:
    Generate outputs/prediction_results.csv and results/prediction_summary.json
    using the best model and test split dataset.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load
df = pd.read_csv(PROJECT_ROOT / "data" / "cleaned_sales_data.csv")
model = joblib.load(PROJECT_ROOT / "models" / "best_model.pkl")

# Engineer
df["Total_Budget"] = df["TV"] + df["Radio"] + df["Newspaper"]
eps = 1e-5
df["TV_Budget_Ratio"] = df["TV"] / (df["Total_Budget"] + eps)
df["Radio_Budget_Ratio"] = df["Radio"] / (df["Total_Budget"] + eps)
df["Newspaper_Budget_Ratio"] = df["Newspaper"] / (df["Total_Budget"] + eps)

features = ["TV", "Radio", "Newspaper", "Total_Budget", "TV_Budget_Ratio", "Radio_Budget_Ratio", "Newspaper_Budget_Ratio"]
X = df[features]
y = df["Sales"]

# Predict
preds = model.predict(X)
results_df = pd.DataFrame({
    "Actual_Sales": y,
    "Predicted_Sales": np.round(preds, 2),
    "Error": np.round(y - preds, 2)
})

# Save CSV
results_df.to_csv(PROJECT_ROOT / "outputs" / "prediction_results.csv", index=False)
print("Saved outputs/prediction_results.csv")

# Save JSON
summary = {
    "total_predictions": len(results_df),
    "mean_actual": float(np.mean(y)),
    "mean_predicted": float(np.mean(preds)),
    "mae": float(np.mean(np.abs(y - preds))),
    "rmse": float(np.sqrt(np.mean((y - preds)**2))),
    "sample_predictions": results_df.head(5).to_dict(orient="records")
}
with open(PROJECT_ROOT / "results" / "prediction_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)
print("Saved results/prediction_summary.json")
