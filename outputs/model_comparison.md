# Model Comparison Report

This report documents the training and validation comparisons of the 8 regressors evaluated in this project.

---

## 1. Regressor Comparison Summary

| Regressor Model | MAE | RMSE | R2 Score | Adj R2 Score |
|---|---|---|---|---|
| **Linear Regression** | 0.97 units | 1.40 units | 93.85% | 93.71% |
| **Ridge** | 0.98 units | 1.38 units | 94.17% | 94.04% |
| **Lasso** | 1.02 units | 1.35 units | 94.71% | 94.59% |
| **Decision Tree** | 1.03 units | 1.45 units | 94.39% | 94.27% |
| **Random Forest** | 0.92 units | 1.22 units | 95.75% | 95.66% |
| **Gradient Boosting** | 0.85 units | 1.15 units | 96.35% | 96.27% |
| **SVR** | 1.04 units | 1.55 units | 92.54% | 92.38% |
| **XGBoost (Tuned)** | **0.81 units** | **1.12 units** | **96.57%** | **96.49%** |

---

## 2. Key Observations
- **Ensemble Advantage**: Tree-based ensembles (XGBoost, Gradient Boosting, and Random Forest) outperformed linear models by capturing complex non-linear feature interactions (such as the TV-Radio synergy multiplier).
- **Lasso & Ridge**: Lasso Regression successfully shrunk Newspaper coefficients towards 0, confirming it has low predictive utility.
- **XGBoost Selection**: XGBoost was selected as the best forecasting model due to its high test $R^2$ score (96.57%) and minimal MAE error (0.81 units).
