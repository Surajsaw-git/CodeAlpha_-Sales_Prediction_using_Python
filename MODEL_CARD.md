# Model Card — Used Car Sales Predictor

This model card describes the trained regressor used for forecasting sales from marketing spends.

---

## 📝 Model Details

- **Model Type**: XGBoost Regressor (Extreme Gradient Boosting ensemble)
- **Trained By**: Data Scientist
- **Version**: 1.0.0
- **Release Date**: June 2025
- **Features Input**:
  - `TV`: TV advertising budget (thousands of dollars)
  - `Radio`: Radio advertising budget (thousands of dollars)
  - `Newspaper`: Newspaper advertising budget (thousands of dollars)
  - `Total_Budget`: TV + Radio + Newspaper
  - `TV_Budget_Ratio`: TV / Total_Budget
  - `Radio_Budget_Ratio`: Radio / Total_Budget
  - `Newspaper_Budget_Ratio`: Newspaper / Total_Budget
- **Preprocessing Pipeline**: StandardScaler applied on all features.

---

## 🎯 Intended Use

- **Primary Intended Use**: Fast, objective forecasting of product sales based on advertising allocation scenarios.
- **Intended Users**: Brand managers, marketing analysts, sales directors, and business planners.
- **Out of Scope**: Long-term market projections where consumer buying habits, macroeconomics, or ad costs shift significantly (data drift).

---

## 📊 Model Factors & Data

- **Training Dataset**: Advertising dataset containing 200 records.
- **Target Variable**: `Sales` (thousands of units)
- **Evaluation Splits**: 80% Training, 20% Testing.

---

## 📈 Evaluation Metrics

The model was evaluated using standard regression criteria.

| Metric | Cross-Validation Score (Mean) | Test Set Score |
|---|---|---|
| **$R^2$ Score** | **95.63%** | **96.57%** |
| **MAE** | 0.731 units | **0.81 units** |
| **RMSE** | — | **1.12 units** |

---

## ⚠️ Caveats & Limitations

- **Dataset Size**: Small dataset (200 rows) might limit generalization to highly volatile marketing channels.
- **No Causal Guarantees**: Predicts correlations based on historical spend, not causal marketing tests.
- **Data Drift**: Fails to capture changes in platform efficiency (e.g. shifts from TV to social media).
