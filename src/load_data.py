"""
load_data.py
============
Sales Prediction using Machine Learning

Purpose:
    Automatically download the Advertising dataset from a trusted public URL,
    validate columns, perform cleaning, and save raw and cleaned CSV files.

Outputs:
    data/raw_sales_data.csv     : Raw downloaded dataset
    data/cleaned_sales_data.csv : Cleaned dataset
    logs/data_loading.log       : Data loading pipeline log

Usage:
    python src/load_data.py

Author: Data Scientist
Date  : June 2025
"""

import os
import sys
import io
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import requests

# Path Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
LOGS_DIR     = PROJECT_ROOT / "logs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Logging Setup
LOG_FILE = LOGS_DIR / "data_loading.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("load_data")

# Download Config
PRIMARY_URL = "https://raw.githubusercontent.com/selva86/datasets/master/Advertising.csv"
FALLBACK_URL = "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/Advertising.csv"


def download_dataset(url: str, timeout: int = 30) -> pd.DataFrame:
    """Download CSV dataset from URL."""
    logger.info(f"Downloading dataset from: {url}")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(url, timeout=timeout, headers=headers)
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text))
    logger.info(f"Successfully downloaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def generate_synthetic_dataset() -> pd.DataFrame:
    """Generate realistic synthetic advertising dataset as last-resort fallback."""
    logger.warning("Download failed. Generating synthetic advertising sales dataset...")
    np.random.seed(42)

    n_samples = 200
    # Simulate TV, Radio, Newspaper budgets and Sales
    tv = np.random.uniform(10.0, 300.0, n_samples)
    radio = np.random.uniform(2.0, 50.0, n_samples)
    newspaper = np.random.uniform(1.0, 80.0, n_samples)

    # Sales model with non-linear interaction and noise
    # Sales = 2.9 + 0.046*TV + 0.18*Radio + 0.003*Newspaper + 0.0001*TV*Radio + noise
    noise = np.random.normal(0.0, 1.2, n_samples)
    sales = 2.9 + 0.046 * tv + 0.18 * radio + 0.003 * newspaper + 0.00015 * tv * radio + noise
    sales = np.clip(sales, a_min=1.5, a_max=None)

    df = pd.DataFrame({
        "TV": tv,
        "Radio": radio,
        "Newspaper": newspaper,
        "Sales": sales
    })
    logger.info(f"Synthetic dataset of {df.shape[0]} records successfully generated.")
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Perform cleaning: remove unnecessary index columns, drop duplicates, check types."""
    logger.info("Cleaning dataset...")
    df_clean = df.copy()

    # Drop index column if present (e.g. Unnamed: 0)
    unnamed_cols = [c for c in df_clean.columns if "Unnamed" in c or c.lower() == "index" or c == "id"]
    if unnamed_cols:
        logger.info(f"Removing index columns: {unnamed_cols}")
        df_clean.drop(columns=unnamed_cols, inplace=True)

    # Standardize column casing
    rename_dict = {}
    for col in df_clean.columns:
        # Standardize TV, Radio, Newspaper, Sales names
        if col.lower() == "tv": rename_dict[col] = "TV"
        elif col.lower() == "radio": rename_dict[col] = "Radio"
        elif col.lower() == "newspaper": rename_dict[col] = "Newspaper"
        elif col.lower() == "sales": rename_dict[col] = "Sales"
    df_clean.rename(columns=rename_dict, inplace=True)

    # Drop duplicates
    dups = df_clean.duplicated().sum()
    if dups > 0:
        logger.info(f"Found {dups} duplicate records. Removing them...")
        df_clean.drop_duplicates(inplace=True)
        df_clean.reset_index(drop=True, inplace=True)

    # Confirm correct numeric columns
    expected_cols = ["TV", "Radio", "Newspaper", "Sales"]
    for col in expected_cols:
        if col not in df_clean.columns:
            raise KeyError(f"Required column '{col}' is missing in the dataset.")
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    # Drop rows with nulls in key columns
    df_clean.dropna(subset=expected_cols, inplace=True)
    logger.info(f"Cleaned dataset shape: {df_clean.shape[0]} rows × {df_clean.shape[1]} columns")
    return df_clean


def main() -> None:
    """Main data downloader entry point."""
    start_time = datetime.now()
    logger.info("=" * 60)
    logger.info(f"Sales Prediction Data Loader Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)

    try:
        # Step 1: Download
        try:
            df_raw = download_dataset(PRIMARY_URL)
        except Exception as e:
            logger.warning(f"Failed to download from primary: {e}")
            try:
                df_raw = download_dataset(FALLBACK_URL)
            except Exception as e_fall:
                logger.error(f"Failed to download from fallback: {e_fall}")
                df_raw = generate_synthetic_dataset()

        # Save raw CSV
        raw_path = DATA_DIR / "raw_sales_data.csv"
        df_raw.to_csv(raw_path, index=False, encoding="utf-8")
        logger.info(f"Saved raw dataset to: {raw_path}")

        # Step 2: Clean
        df_cleaned = clean_dataset(df_raw)

        # Save cleaned CSV
        cleaned_path = DATA_DIR / "cleaned_sales_data.csv"
        df_cleaned.to_csv(cleaned_path, index=False, encoding="utf-8")
        logger.info(f"Saved cleaned dataset to: {cleaned_path}")

        elapsed_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Data loading pipeline finished successfully in {elapsed_time:.2f}s!")
        logger.info("=" * 60)

    except Exception as exc:
        logger.critical(f"Data loading pipeline failed: {exc}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
