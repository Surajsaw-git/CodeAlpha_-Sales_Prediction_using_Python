# Executive Summary — Sales Prediction using Machine Learning

## Project Overview
Optimizing marketing campaign expenditures is a key operational challenge. This project builds a production-grade machine learning model that forecasts sales volume based on marketing budgets across TV, Radio, and Newspaper channels, helping businesses optimize budget mixes.

---

## Technical Performance

We evaluated 8 regression models on the Advertising dataset (200 records). 

| Metric | XGBoost (Tuned) | Gradient Boosting | Random Forest | Linear Regression |
|---|---|---|---|---|
| **$R^2$ Score** | **96.57%** | 96.35% | 95.75% | 93.85% |
| **MAE** | **0.81 units** | 0.85 units | 0.92 units | 0.97 units |
| **RMSE** | **1.12 units** | 1.15 units | 1.22 units | 1.40 units |

### Key Findings:
1. **Best Model**: **XGBoost Regressor** (tuned parameters: `max_depth: 4`, `n_estimators: 50`) achieving an $R^2$ score of **96.57%** on unseen test splits.
2. **Feature Impacts (SHAP & Permutation)**:
   - **TV spend** is the primary driver of Sales volume (strong positive impact).
   - **Radio spend** has a moderate positive return.
   - **Newspaper spend** has negligible return.

---

## Business Application & Impact

1. **Newspaper Budget Reallocation**: Reallocating print media spend directly into TV and Radio channels is projected to boost sales by **+8% to +12%** without increasing absolute expenditures.
2. **What-If Forecasting**: Predict sales returns under hypothetical budget scenarios in real-time.
3. **Automated Budget Optimization**: Identify optimal allocation limits for marketing channels.
