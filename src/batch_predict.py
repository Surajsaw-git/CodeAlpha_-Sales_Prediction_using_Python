"""
batch_predict.py
================
Sales Prediction using Machine Learning

Purpose:
    Perform batch predictions on an input CSV file and export the predictions
    to an output CSV file.

Usage:
    python src/batch_predict.py --input data/sample_prediction_input.csv --output outputs/sample_prediction_output.csv

Author: Data Scientist
Date  : June 2025
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.predict import load_model_artifacts, process_features

# Logs
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)
LOG_FILE = LOGS_DIR / "batch_predict.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger("batch_predict")


def perform_batch_prediction(input_path: str, output_path: str) -> None:
    """Load input CSV, predict sales, and save output CSV."""
    logger.info(f"Starting batch prediction. Input: {input_path} | Output: {output_path}")

    model, _ = load_model_artifacts()

    # Load input
    df = pd.read_csv(input_path)
    logger.info(f"Loaded batch input file containing {df.shape[0]} rows.")

    # Validate columns
    required = ["TV", "Radio", "Newspaper"]
    for col in required:
        if col not in df.columns:
            # Fallback
            df[col] = 100.0  # default

    # Preprocess
    X_batch = process_features(df)

    # Run predictions
    predictions = model.predict(X_batch)

    # Attach predictions
    df["predicted_sales"] = np.round(predictions, 2)

    # Save output
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Batch prediction completed. Saved results to {output_path}")


def create_sample_input_csv(dest_path: str) -> None:
    """Create a sample input CSV file to demonstrate the batch predict functionality."""
    samples = [
        {"TV": 230.1, "Radio": 37.8, "Newspaper": 69.2},
        {"TV": 44.5, "Radio": 39.3, "Newspaper": 45.1},
        {"TV": 17.2, "Radio": 45.9, "Newspaper": 69.3},
        {"TV": 151.5, "Radio": 41.3, "Newspaper": 58.5},
        {"TV": 180.8, "Radio": 10.8, "Newspaper": 58.4}
    ]
    df = pd.DataFrame(samples)
    Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest_path, index=False)
    logger.info(f"Sample input CSV created at: {dest_path}")


def main() -> None:
    """Main command-line entry point."""
    parser = argparse.ArgumentParser(description="Batch prediction tool for sales model")
    parser.add_argument("--input", type=str, default="data/sample_prediction_input.csv", help="Path to input CSV file")
    parser.add_argument("--output", type=str, default="outputs/sample_prediction_output.csv", help="Path to output CSV file")
    args = parser.parse_args()

    # Create sample file if it doesn't exist
    if not Path(args.input).exists() and args.input == "data/sample_prediction_input.csv":
        create_sample_input_csv(args.input)

    try:
        perform_batch_prediction(args.input, args.output)
    except Exception as e:
        logger.error(f"Batch prediction pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
