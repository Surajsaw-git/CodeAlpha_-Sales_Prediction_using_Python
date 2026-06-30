"""
dashboard.py
============
Sales Prediction using Machine Learning

Purpose:
    Streamlit interactive dashboard for dataset overview, correlation analysis,
    model performance, feature importance comparison, real-time single and
    what-if predictions, ROI Calculator, and history CSV exports.

Usage:
    streamlit run src/dashboard.py

Author: Data Scientist
Date  : June 2025
"""

import os
import sys
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Config paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
MODELS_DIR   = PROJECT_ROOT / "models"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"

sys.path.append(str(PROJECT_ROOT))
from src.predict import predict_sales, predict_what_if, load_model_artifacts

st.set_page_config(
    page_title="Sales Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 Sales Prediction Dashboard")
st.markdown("### Production-Grade Marketing Allocation ROI Forecasting")
st.write("---")

# Load data helper
@st.cache_data
def get_data():
    path = DATA_DIR / "cleaned_sales_data.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()

df = get_data()

# ===========================================================================
# SIDEBAR FILTERS
# ===========================================================================
st.sidebar.header("🛠️ Campaign Filters")
if not df.empty:
    max_tv = float(df["TV"].max())
    max_rad = float(df["Radio"].max())
    max_news = float(df["Newspaper"].max())

    min_tv = st.sidebar.slider("Min TV Spend (Thousands)", 0.0, max_tv, 0.0, 5.0)
    min_rad = st.sidebar.slider("Min Radio Spend (Thousands)", 0.0, max_rad, 0.0, 2.0)

    # Filter
    filtered_df = df[(df["TV"] >= min_tv) & (df["Radio"] >= min_rad)]
else:
    filtered_df = pd.DataFrame()

# ===========================================================================
# MAIN TABS
# ===========================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Overview & Correlation",
    "🔮 Scenario Prediction (What-If)",
    "💰 ROI Calculator",
    "🤖 Model Performance & Diagnostics",
    "🔍 Feature Diagnostics & SHAP"
])

# ---------------------------------------------------------------------------
# TAB 1: OVERVIEW & CORRELATION
# ---------------------------------------------------------------------------
with tab1:
    if filtered_df.empty:
        st.warning("No records match the selected sidebar filters.")
    else:
        st.subheader("Key Marketing Metrics (KPIs)")
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Campaigns Analyzed", f"{len(filtered_df):,}")
        col2.metric("Avg TV Spend", f"₹ {filtered_df['TV'].mean():,.1f}k")
        col3.metric("Avg Radio Spend", f"₹ {filtered_df['Radio'].mean():,.1f}k")
        col4.metric("Avg Newspaper Spend", f"₹ {filtered_df['Newspaper'].mean():,.1f}k")

        st.markdown("### Correlation Explorer")
        corr = filtered_df.corr()
        fig_corr = px.imshow(
            corr, text_auto=True, color_continuous_scale="RdBu_r",
            title="Pearson Correlation Coefficients Matrix"
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("### Joint Relationship Plots")
        media_choice = st.selectbox("Select Advertising Medium", ["TV", "Radio", "Newspaper"])
        fig_rel = px.scatter(
            filtered_df, x=media_choice, y="Sales", trendline="ols",
            title=f"Sales volume vs. {media_choice} Advertising Budget",
            color_discrete_sequence=["#3498DB"]
        )
        st.plotly_chart(fig_rel, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: SCENARIO PREDICTION (WHAT-IF)
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("🔮 Campaign What-If Scenario Analyzer")
    st.write("Compare baseline sales predictions against modified media configurations:")

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    pred_col1, pred_col2 = st.columns(2)

    with pred_col1:
        tv_base = st.number_input("Baseline TV Spend (Thousands)", min_value=0.0, max_value=500.0, value=150.0)
        radio_base = st.number_input("Baseline Radio Spend (Thousands)", min_value=0.0, max_value=100.0, value=30.0)
        news_base = st.number_input("Baseline Newspaper Spend (Thousands)", min_value=0.0, max_value=100.0, value=20.0)

    with pred_col2:
        tv_delta = st.slider("TV Allocation Change (%)", -100, 100, 20, step=5)
        radio_delta = st.slider("Radio Allocation Change (%)", -100, 100, -10, step=5)
        news_delta = st.slider("Newspaper Allocation Change (%)", -100, 100, 0, step=5)

    if st.button("🔮 Run What-If Prediction", type="primary"):
        budgets = {"TV": tv_base, "Radio": radio_base, "Newspaper": news_base}
        try:
            res = predict_what_if(
                budgets,
                delta_tv=tv_delta / 100.0,
                delta_radio=radio_delta / 100.0,
                delta_newspaper=news_delta / 100.0
            )

            # Display card
            base_sales = res["baseline_sales"]
            scen_sales = res["scenario_sales"]
            diff = res["difference"]
            pct = res["percentage_change"]

            st.success(f"### Scenario Sales: {scen_sales:.2f} units (Baseline: {base_sales:.2f})")
            st.info(f"**Sales Variance:** {diff:+.2f} units ({pct:+.2f}%)")

            # Save history log
            hist_rec = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Base_TV": tv_base,
                "Base_Radio": radio_base,
                "Base_Newspaper": news_base,
                "TV_Change": f"{tv_delta}%",
                "Radio_Change": f"{radio_delta}%",
                "Predicted_Sales": scen_sales,
                "Variance": diff
            }
            st.session_state["prediction_history"].append(hist_rec)

        except Exception as e:
            st.error(f"Inference failed: {e}")

    # History Table
    if st.session_state["prediction_history"]:
        st.markdown("### 📋 Prediction History Logs")
        hist_df = pd.DataFrame(st.session_state["prediction_history"])
        st.dataframe(hist_df)

        csv = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export History Logs to CSV",
            data=csv,
            file_name="sales_what_if_history.csv",
            mime="text/csv"
        )

# ---------------------------------------------------------------------------
# TAB 3: ROI CALCULATOR
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("💰 Marketing Channel ROI Calculator")
    st.write("Calculate return on investment based on media spend correlations:")

    col_roi1, col_roi2 = st.columns(2)

    with col_roi1:
        tv_budget = st.number_input("TV Ad Spend (Thousands)", min_value=0.0, max_value=500.0, value=100.0, key="tv_roi")
        rad_budget = st.number_input("Radio Ad Spend (Thousands)", min_value=0.0, max_value=100.0, value=30.0, key="rad_roi")
        news_budget = st.number_input("Newspaper Ad Spend (Thousands)", min_value=0.0, max_value=100.0, value=10.0, key="news_roi")

    with col_roi2:
        unit_price = st.number_input("Retail Price per Sales Unit (INR)", min_value=1.0, max_value=10000.0, value=500.0)

    if st.button("💰 Calculate ROI return", type="primary"):
        try:
            budgets = {"TV": tv_budget, "Radio": rad_budget, "Newspaper": news_budget}
            res = predict_sales(budgets)
            sales = res["predicted_sales"]

            total_spend = tv_budget + rad_budget + news_budget
            total_revenue = sales * 1000 * unit_price / 1000.0 # Standard unit multiplier
            net_profit = total_revenue - total_spend
            roi_pct = (net_profit / total_spend) * 100 if total_spend > 0 else 0.0

            st.success(f"### Predicted Sales Volume: {sales:.2f} thousand units")
            st.metric("Estimated Net Revenue (Thousands)", f"₹ {total_revenue:,.2f}")
            st.metric("Net Marketing Profit (Thousands)", f"₹ {net_profit:,.2f}")
            st.metric("Campaign ROI Percentage", f"{roi_pct:.2f}%")

        except Exception as e:
            st.error(f"Inference error: {e}")

# ---------------------------------------------------------------------------
# TAB 4: MODEL PERFORMANCE & DIAGNOSTICS
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("📈 Model Evaluation Results")

    comparison_file = PROJECT_ROOT / "results" / "model_comparison.json"
    if comparison_file.exists():
        with open(comparison_file) as f:
            comparison = json.load(f)

        comp_df = pd.DataFrame(comparison).T
        st.dataframe(comp_df.style.highlight_max(subset=["R2", "Explained_Variance"], color="#D4EFDF")
                     .highlight_min(subset=["MAE", "RMSE", "MAPE"], color="#FADBD8"))

        fig_r2 = px.bar(
            comp_df.reset_index(), x="index", y="R2",
            title="Model R2 Score Comparison (Higher is Better)",
            color="R2", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_r2, use_container_width=True)

        fig_mae = px.bar(
            comp_df.reset_index(), x="index", y="MAE",
            title="Mean Absolute Error Comparison (Lower is Better)",
            color="MAE", color_continuous_scale="Reds_r"
        )
        st.plotly_chart(fig_mae, use_container_width=True)
    else:
        st.info("Run model training to populate comparison metrics.")

# ---------------------------------------------------------------------------
# TAB 5: FEATURE DIAGNOSTICS & SHAP
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("🔍 Model Interpretability Diagnostics")

    # Feature Importance
    feat_imp_file = OUTPUTS_DIR / "feature_importance.csv"
    if feat_imp_file.exists():
        feat_df = pd.read_csv(feat_imp_file)
        fig_feat = px.bar(
            feat_df, x="Importance", y="Feature", orientation="h",
            title="XGBoost Feature Importances",
            color="Importance", color_continuous_scale="Purples"
        )
        fig_feat.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_feat, use_container_width=True)

    # Permutation Importance Report
    perm_report_file = OUTPUTS_DIR / "permutation_importance_report.md"
    if perm_report_file.exists():
        with open(perm_report_file, encoding="utf-8") as f:
            st.markdown(f.read())

    # SHAP beeswarm Plot
    shap_plot = OUTPUTS_DIR / "shap_summary_plot.png"
    if shap_plot.exists():
        st.markdown("### SHAP summary Beeswarm Plot")
        st.image(str(shap_plot), caption="SHAP Summary Plot showing positive/negative budget feature impact directions.")
