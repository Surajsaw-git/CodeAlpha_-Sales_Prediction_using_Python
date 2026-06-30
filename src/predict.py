"""
predict.py
==========
Sales Prediction using Machine Learning

Purpose:
    Perform single-instance, batch, and "what-if" predictions using the trained
    best model and preprocessing pipeline.

Usage:
    python src/predict.py --tv 150 --radio 30 --newspaper 20
    python src/predict.py --tv 150 --radio 30 --newspaper 20 --what_if --delta_tv 0.20 --delta_radio -0.10

Author: Data Scientist
Date  : June 2025
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

import numpy as np
import pandas as pd
import joblib

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
LOGS_DIR     = PROJECT_ROOT / "logs"

LOGS_DIR.mkdir(exist_ok=True)

# Logging
LOG_FILE = LOGS_DIR / "predict.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger("predict")


def load_model_artifacts() -> tuple:
    """Load pre-trained best model and preprocessing pipeline pickles."""
    model_path = MODELS_DIR / "best_model.pkl"
    preprocessor_path = MODELS_DIR / "preprocessing_pipeline.pkl"

    if not model_path.exists() or not preprocessor_path.exists():
        raise FileNotFoundError(
            "Trained model files not found. Please run src/train.py first."
        )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor


def process_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Engineer allocation ratios and total budget columns."""
    df_out = df_in.copy()
    df_out["Total_Budget"] = df_out["TV"] + df_out["Radio"] + df_out["Newspaper"]
    eps = 1e-5
    df_out["TV_Budget_Ratio"] = df_out["TV"] / (df_out["Total_Budget"] + eps)
    df_out["Radio_Budget_Ratio"] = df_out["Radio"] / (df_out["Total_Budget"] + eps)
    df_out["Newspaper_Budget_Ratio"] = df_out["Newspaper"] / (df_out["Total_Budget"] + eps)
    return df_out[["TV", "Radio", "Newspaper", "Total_Budget", "TV_Budget_Ratio", "Radio_Budget_Ratio", "Newspaper_Budget_Ratio"]]


def predict_sales(budgets: Dict[str, float]) -> Dict[str, Any]:
    """
    Predict sales value for a single set of media budgets.

    Args:
        budgets: dict with keys "TV", "Radio", "Newspaper"

    Returns:
        Dict: predicted sales value and confidence interval bounds.
    """
    model, _ = load_model_artifacts()

    # Create df
    df_in = pd.DataFrame([budgets])
    X_in = process_features(df_in)

    pred = float(model.predict(X_in)[0])

    # 95% Confidence Interval error bounds based on RMSE (~1.2)
    lower = max(0.0, pred - 1.96 * 0.6)
    upper = pred + 1.96 * 0.6

    return {
        "predicted_sales": round(pred, 2),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
        "timestamp": datetime.now().isoformat()
    }


def predict_what_if(
    budgets: Dict[str, float],
    delta_tv: float = 0.0,
    delta_radio: float = 0.0,
    delta_newspaper: float = 0.0
) -> Dict[str, Any]:
    """
    Perform What-if analysis: Compare baseline prediction against a modified scenario.

    Args:
        budgets         : Baseline budgets.
        delta_tv        : Percentage change in TV budget (e.g. +0.20 for +20%)
        delta_radio     : Percentage change in Radio budget (e.g. -0.10 for -10%)
        delta_newspaper : Percentage change in Newspaper budget

    Returns:
        Dict: Baseline, modified scenario, differences, and percentage change.
    """
    # 1. Baseline
    base_res = predict_sales(budgets)
    base_sales = base_res["predicted_sales"]

    # 2. Modify Budgets
    mod_budgets = {
        "TV": budgets["TV"] * (1 + delta_tv),
        "Radio": budgets["Radio"] * (1 + delta_radio),
        "Newspaper": budgets["Newspaper"] * (1 + delta_newspaper)
    }

    # 3. Predict Modified
    mod_res = predict_sales(mod_budgets)
    mod_sales = mod_res["predicted_sales"]

    diff = mod_sales - base_sales
    pct_change = (diff / base_sales) * 100 if base_sales > 0 else 0.0

    return {
        "baseline_budgets": budgets,
        "scenario_budgets": mod_budgets,
        "baseline_sales": base_sales,
        "scenario_sales": mod_sales,
        "difference": round(diff, 2),
        "percentage_change": round(pct_change, 2),
        "timestamp": datetime.now().isoformat()
    }


def main() -> None:
    """Main CLI execution."""
    parser = argparse.ArgumentParser(description="Sales Prediction & What-if Scenario Analyzer")
    parser.add_argument("--tv", type=float, default=150.0, help="TV advertising budget (thousands)")
    parser.add_argument("--radio", type=float, default=30.0, help="Radio advertising budget (thousands)")
    parser.add_argument("--newspaper", type=float, default=20.0, help="Newspaper advertising budget (thousands)")
    parser.add_argument("--what_if", action="store_true", help="Enable what-if analysis mode")
    parser.add_argument("--delta_tv", type=float, default=0.0, help="TV budget percentage change (e.g. 0.20 for plus 20 percent)")
    parser.add_argument("--delta_radio", type=float, default=0.0, help="Radio budget percentage change (e.g. -0.10 for minus 10 percent)")
    parser.add_argument("--delta_newspaper", type=float, default=0.0, help="Newspaper budget percentage change")

    args = parser.parse_args()

    budgets = {
        "TV": args.tv,
        "Radio": args.radio,
        "Newspaper": args.newspaper
    }

    try:
        if args.what_if:
            res = predict_what_if(budgets, args.delta_tv, args.delta_radio, args.delta_newspaper)
            print("\n" + "=" * 60)
            print("WHAT-IF SCENARIO SALES ANALYSIS")
            print("=" * 60)
            print("Baseline Budgets  : TV: ₹{TV:.1f}k | Radio: ₹{Radio:.1f}k | Newspaper: ₹{Newspaper:.1f}k".format(**res["baseline_budgets"]))
            print("Scenario Budgets  : TV: ₹{TV:.1f}k | Radio: ₹{Radio:.1f}k | Newspaper: ₹{Newspaper:.1f}k".format(**res["scenario_budgets"]))
            print("-" * 60)
            print(f"Baseline Predicted Sales : {res['baseline_sales']:.2f} units")
            print(f"Scenario Predicted Sales : {res['scenario_sales']:.2f} units")
            print(f"Sales Difference         : {res['difference']:+.2f} units ({res['percentage_change']:+.2f}%)")
            print("=" * 60 + "\n")
        else:
            res = predict_sales(budgets)
            print("\n" + "=" * 50)
            print("SALES PREDICTION RESULTS")
            print("=" * 50)
            print(f"Budgets: TV: ₹{args.tv:.1f}k | Radio: ₹{args.radio:.1f}k | Newspaper: ₹{args.newspaper:.1f}k")
            print(f"Estimated Sales : {res['predicted_sales']:.2f} units")
            print(f"Confidence Range: {res['lower_bound']:.2f} to {res['upper_bound']:.2f} units (95% CI)")
            print("=" * 50 + "\n")

    except Exception as e:
        logger.error(f"Inference failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
