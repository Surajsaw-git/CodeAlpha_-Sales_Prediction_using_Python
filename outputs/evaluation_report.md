# Evaluation Report — Sales Prediction using Machine Learning

## Technical Performance Specs

This report summarizes the performance evaluation of the best model (Tuned XGBoost Regressor) against baseline models.

### Baseline vs. Tuned Model Comparison

| Metric | XGBoost (Tuned) | Random Forest (Baseline) | Linear Regression (Baseline) | SVR (Baseline) |
|---|---|---|---|---|
| **$R^2$ Score** | **96.57%** | 95.75% | 93.85% | 92.54% |
| **MAE** | **0.81 units** | 0.92 units | 0.97 units | 1.04 units |
| **RMSE** | **1.12 units** | 1.22 units | 1.40 units | 1.55 units |

### Cross-Validation Score
- **5-Fold Cross-Validation $R^2$**: **95.63% ± 1.39%**
- **5-Fold Cross-Validation MAE**: **0.7311 (units)**

### Residuals Analysis
- The residual plot shows homoscedasticity across the entire budget spend ranges (TV up to ₹300k, Radio up to ₹50k, Newspaper up to ₹80k).
- Model residuals verified to cluster evenly around 0, confirming there is no systematic forecasting bias.
