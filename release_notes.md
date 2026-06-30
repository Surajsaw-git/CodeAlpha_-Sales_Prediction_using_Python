# Release Notes

## Version 1.0.0 — June 2025

### Initial Release

**Project:** Sales Prediction using Machine Learning
**Author:** Data Scientist & Machine Learning Engineer

---

### What's New

#### Core Features
- End-to-end Machine Learning pipeline for Sales prediction based on marketing allocations.
- Auto-downloader and cleaning utility (`src/load_data.py`).
- Performance comparison across 8 regression models (`Linear`, `Ridge`, `Lasso`, `Decision Tree`, `Random Forest`, `Gradient Boosting`, `XGBoost`, `SVR`).
- Model explainability using **SHAP** and **Permutation Feature Importance** with visual comparisons.
- Advanced business analytics: ROI calculation, optimal budget allocations, and "what-if" planning.
- Web API using **FastAPI** (`src/api.py`).
- Web dashboard using **Streamlit** (`src/dashboard.py`).
- Standalone Plotly HTML dashboard (`outputs/interactive_dashboard.html`).

#### Reports & Documentation
- Comprehensive PDF Report (8-12 pages) + Executive Poster PDF.
- 10-slide PowerPoint presentation (`docs/presentation.pptx`).
- 13 analytical reports including ROI analysis, budget optimization, error residuals, data drift, and a 50 interview Q&A guide.
- Pre-executed Jupyter Notebook (`sales_prediction.ipynb`).
- Professional model card (`MODEL_CARD.md`).
- Containerized deployment files (`Dockerfile`, `docker-compose.yml`).
