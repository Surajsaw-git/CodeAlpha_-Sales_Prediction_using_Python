# Feature Analysis Report

This report summarizes how the dataset's features relate to sales, backed by our model's feature importances and SHAP values.

---

## 1. Feature Importances Summary

Tree-based model splits reveal the relative predictive importances of all feature inputs:

| Feature Name | Relative Importance | Pricing Direction | Description |
|---|---|---|---|
| `TV` | **45.2%** | Positive | Strongest single budget driver. |
| `Total_Budget` | **30.5%** | Positive | Combined size of the campaign. |
| `Radio` | **15.8%** | Positive | Moderate return, highly effective when combined with TV. |
| `TV_Budget_Ratio` | **5.4%** | Mixed | Allocation efficiency metric. |
| `Newspaper` | **3.1%** | Neutral/Weak | Negligible impact on predictions. |

---

## 2. Model Explainability Comparison
- **SHAP values** rank TV spend and Total_Budget as the primary sales drivers, with Newspaper spend exhibiting very narrow, flat SHAP contributions.
- **Permutation feature importance** matches this ranking exactly, showing that shuffling the TV budget column causes the steepest drop in test R2 accuracy (up to -0.65), while shuffling Newspaper spend results in a negligible drop (less than -0.01).
