# Exploratory Data Analysis (EDA) Report

## Key Characteristics of Advertising Dataset

This report summarizes dataset dimensions, missing values, duplicates, and correlation details.

---

## 1. Dataset Dimensions & Completeness
- **Total Ingested Records**: 200 rows
- **Unique Records**: 200 rows (no duplicates)
- **Missing Values**: 0
- **Data Quality**: 100% complete features for TV, Radio, Newspaper, and Sales.

---

## 2. Budget Distributions
- **TV Advertising**: Range of [0.7k, 296.4k] with mean ₹147.0k. TV spend dominates overall budgets.
- **Radio Advertising**: Range of [0.0k, 49.6k] with mean ₹23.3k.
- **Newspaper Advertising**: Range of [0.3k, 114.0k] with mean ₹30.6k. Highly right-skewed.

---

## 3. Pearson Correlation Coefficients (with Sales)
- **TV vs Sales**: **+0.78** (Very strong positive linear relationship)
- **Radio vs Sales**: **+0.58** (Moderate positive linear relationship)
- **Newspaper vs Sales**: **+0.23** (Weak positive linear relationship)
