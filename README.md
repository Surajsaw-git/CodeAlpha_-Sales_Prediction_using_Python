<div align="center">

# 📊 Sales Prediction using Machine Learning

### End-to-End Production-Grade Marketing Allocation ROI Forecasting Pipeline

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-20.10+-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikitlearn-1.2+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-2026EC?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-0.42+-FF5722?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A complete, production-ready Sales forecasting system designed to optimize marketing ad spend mixes across TV, Radio, and Newspaper channels. Equipped with interactive Streamlit dashboards, Plotly HTML dashboards, FastAPI microservice, SHAP and permutation explainability, and Docker Compose orchestration.**

[📓 Notebook](notebooks/sales_prediction.ipynb) • [📄 Report](docs/project_report.pdf) • [🎯 Slides](docs/presentation.pptx) • [📋 Results](results/) • [🌐 API Documentation](docs/api_documentation.md)

</div>

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Business Problem](#-business-problem)
- [Dataset Characteristics](#-dataset-characteristics)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Usage Guide](#-usage-guide)
- [Technical Architecture](#-technical-architecture)
- [Model Comparison](#-model-performance-comparison)
- [Model Diagnostics & SHAP](#-model-explainability-shap)
- [API Endpoints](#-fastapi-prediction-endpoints)
- [Docker Deployment](#-docker-containerized-deployment)
- [FAQ](#-faq)
- [Author](#-author)
- [License](#-license)

---

## 🎯 Project Overview

This project implements a **comprehensive machine learning system** designed to predict product sales based on advertising expenditures. By training and comparing 8 different regression models and optimizing the best candidate using GridSearchCV, the final tuned XGBoost model achieves an $R^2$ accuracy of **96.57%** on unseen test splits.

---

## 💼 Business Problem

**Challenge**: Maximizing sales returns requires strategic budget allocations across TV, Radio, and Newspaper channels. Over-funding low-ROI media (like Newspaper) causes budget waste, while under-funding high-ROI channels (like TV and Radio) caps sales growth.

**Solution**: This system provides marketing managers with data-driven allocation recommendations, featuring:
1. **Marketing ROI Analysis**: TV and Radio spends are identified as primary sales drivers.
2. **What-If Planning**: Compare baseline sales against modified ad budgets in real-time.
3. **Budget Reallocation Strategy**: Shifting Newspaper print spend entirely to TV/Radio is projected to increase product sales by **+8% to +12%** without increasing absolute expenditures.

---

## 📊 Dataset Characteristics

The model is trained on the classic Advertising dataset containing **200 records**.

### Ingested Specifications:
- **TV**: Advertising budget in thousands of dollars.
- **Radio**: Advertising budget in thousands of dollars.
- **Newspaper**: Advertising budget in thousands of dollars.
- **Sales**: Target Variable (thousands of product units).

---

## 📁 Project Structure

```
Task4/
│
├── data/
│   ├── raw_sales_data.csv                # Raw dataset (downloaded)
│   ├── cleaned_sales_data.csv            # Cleaned & preprocessed dataset
│   └── sample_prediction_input.csv       # Sample batch prediction input
│
├── notebooks/
│   └── sales_prediction.ipynb            # Pre-executed Jupyter Notebook
│
├── src/
│   ├── load_data.py                      # Data downloading & validation
│   ├── train.py                          # Model training, tuning, & evaluation
│   ├── predict.py                        # Inference script with Single/Batch/What-if modes
│   ├── api.py                            # FastAPI prediction API
│   ├── batch_predict.py                  # Batch prediction utility
│   ├── dashboard.py                      # Streamlit dashboard (with ROI Calculator)
│   ├── create_notebook.py               # Programmatic notebook creator
│   ├── fix_notebook.py                   # Notebook syntax cleaner
│   └── verify_nb.py                      # Notebook execution verifier
│
├── outputs/
│   ├── [20 PNG plots]                    # Publication-quality charts (150 DPI)
│   ├── permutation_feature_importance.png # Permutation importance visualization
│   ├── model_performance_dashboard.png   # Metrics dashboard for all regressors
│   ├── interactive_dashboard.html        # Plotly interactive dashboard
│   ├── evaluation_report.md
│   ├── eda_report.md
│   ├── feature_analysis.md
│   ├── business_insights.md
│   ├── business_recommendations.md
│   ├── model_comparison.md
│   ├── feature_selection.md
│   ├── data_quality_report.md
│   ├── error_analysis.md
│   ├── data_drift_report.md
│   ├── shap_report.md                    # SHAP explainability insights
│   ├── permutation_importance_report.md  # Permutation importance report
│   ├── marketing_roi_analysis.md         # TV, Radio, Newspaper ROI metrics
│   ├── budget_optimization_report.md     # Optimal budget allocations
│   ├── api_test_results.md               # API endpoint test logs
│   ├── interview_notes.md                # 50 Q&A
│   ├── prediction_examples.md
│   ├── model_metrics.csv
│   ├── feature_importance.csv
│   ├── prediction_results.csv
│   ├── summary_statistics.csv
│   ├── residuals.csv
│   └── sample_prediction_output.csv      # Batch prediction results
│
├── models/
│   ├── best_model.pkl                    # Best trained regressor (tuned)
│   └── preprocessing_pipeline.pkl        # Fitted scaler/encoders
│
├── results/
│   ├── dataset_summary.json
│   ├── training_summary.json
│   ├── model_summary.json
│   ├── prediction_summary.json
│   └── model_comparison.json
│
├── docs/
│   ├── project_report.pdf                # reportlab generated PDF report (8-12 pages)
│   ├── project_poster.pdf                # One-page PDF poster
│   ├── presentation.pptx                 # python-pptx generated slides (10 slides)
│   ├── executive_summary.md
│   ├── api_documentation.md
│   ├── deployment_guide.md
│   └── data_dictionary.md
│
├── screenshots/
│   ├── project_banner.png
│   ├── feature_importance.png
│   ├── prediction_vs_actual.png
│   ├── residual_plot.png
│   ├── dashboard.png
│   ├── shap_summary.png
│   ├── model_comparison.png
│   ├── workflow.png
│   └── project_architecture.png
│
├── linkedin/
│   ├── linkedin_post.md
│   ├── linkedin_caption.md
│   ├── hashtags.txt
│   ├── cover_banner.png
│   └── carousel.pdf                      # landscape LinkedIn presentation slider
│
├── logs/
│   ├── data_loading.log
│   ├── train.log
│   └── generate_docs.log
│
├── requirements.txt
├── requirements-lock.txt                 # Locked package dependency versions
├── environment.yml
├── VERSION
├── LICENSE
├── .gitignore
├── .gitattributes
├── MODEL_CARD.md
├── Dockerfile
└── docker-compose.yml
```

---

## 🚀 Installation & Setup

### Local Setup
Ensure you have Python 3.10+ and a virtual environment set up:
```bash
# Clone and enter directory
git clone https://github.com/your-username/sales-prediction.git
cd sales-prediction/Task4

# Create and activate venv
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 💻 Usage Guide

### 1. Download & Preprocess Data
```bash
python src/load_data.py
```
- Ingests raw data, drops index counter columns, removes duplicate records, and saves `data/cleaned_sales_data.csv`.

### 2. Train & Evaluate Models
```bash
python src/train.py
```
- Trains 8 regressors, compares performance, runs hyperparameter tuning on the best model, calculates SHAP and permutation importance diagnostics, and generates all 20 charts, reports, and pickle files.

### 3. Single-Instance Inference & What-if Scenario Analyzer
```bash
# Single Prediction
python src/predict.py --tv 150 --radio 30 --newspaper 20

# What-if Scenario Prediction
python src/predict.py --tv 150 --radio 30 --newspaper 20 --what_if --delta_tv 0.20 --delta_radio -0.10
```

### 4. Batch Inference
```bash
python src/batch_predict.py --input data/sample_prediction_input.csv --output outputs/sample_prediction_output.csv
```

### 5. Launch Streamlit Dashboard
```bash
streamlit run src/dashboard.py
```

### 6. Start FastAPI Prediction API
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```
- View Swagger API documentation at `http://127.0.0.1:8000/docs`.

---

## 📊 Model Performance Comparison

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

### Hyperparameter Tuning (XGBoost):
- Chosen params: `max_depth: 4`, `n_estimators: 50`.
- 5-Fold Cross-Validation $R^2$: **95.63% ± 1.39%**.

---

## 🔍 Model Diagnostics & SHAP

Using SHAP summary charts (`outputs/shap_summary_plot.png`) and permutation importance boxplots (`outputs/permutation_feature_importance.png`), we explain how parameters drive valuations:
1. **TV Spend**: Shows the strongest positive return. High budgets strongly push predicted Sales upward.
2. **Radio Spend**: Shows moderate positive contribution. Coordinated campaigns with TV yield optimal returns.
3. **Newspaper Spend**: Negligible return. Permutation tests confirm shuffling print budgets yields close to zero drop in forecasting accuracy.

---

## 🌐 FastAPI Prediction Endpoints

- **`GET /`**: Returns microservice status, version, and loaded model class.
- **`POST /predict`**: Accepts single Pydantic JSON body and returns sales forecast.
- **`POST /predict_whatif`**: Compares baseline budgets vs modified allocations.
- **`POST /predict_batch`**: Predicts sales for multiple budget configurations.

---

## 🐳 Docker Containerized Deployment

Deploy FastAPI and Streamlit together using Docker Compose:
```bash
docker-compose up --build
```
- **FastAPI prediction service**: `http://localhost:8000`
- **Streamlit dashboard UI**: `http://localhost:8501`

---

## 👤 Author

**Data Scientist & ML Engineer**  
Sales Prediction Project  
June 2025

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
