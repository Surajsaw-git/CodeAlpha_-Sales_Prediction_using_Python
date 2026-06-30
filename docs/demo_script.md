# Demo Video Script — Sales Prediction using Machine Learning

This script guides a 3-minute video demonstration of the project codebase, dashboards, and API service.

---

## Part 1: Introduction (0:00 – 0:30)
- **Visual**: Show the running Streamlit dashboard.
- **Audio**: "Welcome to the demonstration of our Sales Prediction project. Optimizing advertising allocations is a key operational challenge. We built an end-to-end Machine Learning pipeline that forecasts product sales based on TV, Radio, and Newspaper budgets, achieving an accuracy of over 96%."

---

## Part 2: Codebase & Pipelines (0:30 – 1:30)
- **Visual**: Open VS Code showing `src/load_data.py` and `src/train.py`.
- **Audio**: "Our codebase is fully modular. First, `load_data.py` automatically downloads the dataset, handles duplicate data, and drops index columns. Next, `train.py` runs a baseline comparison across 8 regressors, automatically selects the best model (which was XGBoost), and tunes it using GridSearchCV. In addition to SHAP values, we calculated Permutation Feature Importance to verify model stability and feature rank correlation."

---

## Part 3: FastAPI Web Service (1:30 – 2:15)
- **Visual**: Show browser at `http://127.0.0.1:8000/docs` (Swagger UI).
- **Audio**: "For microservice integration, we deployed a FastAPI service inside `src/api.py`. It features a health endpoint, single and batch prediction endpoints, and a what-if analysis POST handler validated via Pydantic schemas."

---

## Part 4: Streamlit Dashboard Demo (2:15 – 3:00)
- **Visual**: Interact with the Streamlit app. Toggle inputs, show the ROI Calculator and ROI charts.
- **Audio**: "Finally, we built a user-friendly Streamlit dashboard. It has interactive Plotly charts, correlation explorer, and a built-in ROI Calculator displaying Pearson correlations. Users can run scenario adjustments, check SHAP summaries, and export batch predictions. Thank you for watching!"
