# Feature Engineering Report

## Original Features
- `TV`, `Radio`, `Newspaper` (advertising budgets)

## Engineered Features
- `Total_Budget` (TV + Radio + Newspaper)
- `TV_Budget_Ratio` (TV / Total_Budget)
- `Radio_Budget_Ratio` (Radio / Total_Budget)
- `Newspaper_Budget_Ratio` (Newspaper / Total_Budget)

## Feature Scaling
- Standard Scaler applied to all features to center around 0 with unit variance.

## Reason for Transformations
- **Total_Budget**: Captures the overall marketing size, highly correlated with sales.
- **Budget_Ratios**: Captures budget mix (allocation balance) rather than absolute volumes.
