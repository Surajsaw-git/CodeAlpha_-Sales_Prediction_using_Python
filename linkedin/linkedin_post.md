🚀 **Sales Prediction using Machine Learning — Complete Project**

Optimizing marketing spend across TV, Radio, and Newspaper channels is a key challenge for brand managers. To address this, I built an end-to-end Machine Learning pipeline that forecasts product sales based on channel spends with over 96% accuracy.

---

📊 **Key Technical Achievements:**

✅ **Ingestion Pipeline**: Built `load_data.py` to automatically download, clean, and validate Advertising data, dropping index columns and verifying numeric constraints.
✅ **Feature Engineering**: Derived Total_Budget and mix ratio metrics to capture synergy effects across media budgets.
✅ **Model Pipeline**: Evaluated 8 regression models: Linear, Ridge, Lasso, Decision Tree, Random Forest, SVR, Gradient Boosting, and XGBoost.
✅ **Hyperparameter Tuning**: Run `GridSearchCV` on the best model, backed by 5-fold cross-validation.
✅ **Model Diagnostics**: Generated SHAP beeswarm plots and Permutation Feature Importances to explain budget influence directions.
✅ **Deployments**: Exposed FastAPI prediction microservice (`src/api.py`) with single, batch, and what-if handlers validated via Pydantic, alongside an interactive Streamlit dashboard UI (`src/dashboard.py`) featuring an ROI Calculator.
✅ **Docker Orchestration**: Containerized API and dashboard services using Docker and Docker Compose.

---

📈 **Model Evaluation Results:**

- **Best Model**: Tuned **XGBoost Regressor** ($R^2$ of **96.57%** on unseen test splits).
- **Mean Absolute Error (MAE)**: **0.81 units**
- **5-Fold Cross-Validation R2**: **95.63% ± 1.39%**

---

💻 **Tech Stack:**
Python | scikit-learn | xgboost | shap | fastapi | streamlit | plotly | matplotlib | seaborn | reportlab

---

📁 **Project Deliverables:**
- 📁 Modular Python Scripts & serialized model pickles
- 📊 20 publication-quality charts & Diagrams
- 📄 8-Page PDF Report + PPT Slides + Executive Summary Poster
- 📓 Pre-Executed Jupyter Notebook
- 🐋 Docker container configurations

🔗 Check out the project: [GitHub Repository Link]

#MachineLearning #Python #DataScience #DataAnalysis #FastAPI #Streamlit #SHAP #XGBoost #Regression #DataVisualization #Docker #SoftwareArchitecture #OpenSource #MarketingAnalytics #ROI
