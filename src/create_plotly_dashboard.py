"""
create_plotly_dashboard.py
===========================
Sales Prediction using Machine Learning

Purpose:
    Generate a standalone interactive HTML dashboard using Plotly.

Usage:
    python src/create_plotly_dashboard.py

Author: Data Scientist
Date  : June 2025
"""

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"


def main():
    df_path = DATA_DIR / "cleaned_sales_data.csv"
    if not df_path.exists():
        print("cleaned_sales_data.csv not found. Run load_data.py first.")
        sys.exit(1)

    df = pd.read_csv(df_path)

    # 4-panel subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Sales vs TV Budget (INR)",
            "Sales vs Radio Budget (INR)",
            "Correlation Heatmap",
            "Budget Allocation Mix"
        ),
        specs=[
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "heatmap"}, {"type": "domain"}]
        ]
    )

    # 1. TV vs Sales
    fig.add_trace(
        go.Scatter(
            x=df["TV"], y=df["Sales"],
            mode="markers", marker=dict(color="#3498DB", opacity=0.7),
            name="TV Spend"
        ),
        row=1, col=1
    )

    # 2. Radio vs Sales
    fig.add_trace(
        go.Scatter(
            x=df["Radio"], y=df["Sales"],
            mode="markers", marker=dict(color="#2ECC71", opacity=0.7),
            name="Radio Spend"
        ),
        row=1, col=2
    )

    # 3. Correlation Heatmap
    corr = df.corr()
    fig.add_trace(
        go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            colorscale="Viridis",
            zmin=-1, zmax=1,
            name="Correlation"
        ),
        row=2, col=1
    )

    # 4. Pie Budget Allocation
    avg_tv = df["TV"].mean()
    avg_rad = df["Radio"].mean()
    avg_news = df["Newspaper"].mean()
    fig.add_trace(
        go.Pie(
            labels=["TV", "Radio", "Newspaper"],
            values=[avg_tv, avg_rad, avg_news],
            hole=0.4,
            marker=dict(colors=["#3498DB", "#2ECC71", "#F39C12"]),
            name="Budget Share"
        ),
        row=2, col=2
    )

    # Style
    fig.update_layout(
        title_text="📊 Sales Prediction — Interactive Plotly Dashboard",
        height=800, width=1200,
        showlegend=False,
        template="plotly_white"
    )

    out_path = OUTPUTS_DIR / "interactive_dashboard.html"
    fig.write_html(str(out_path))
    print(f"Interactive HTML dashboard saved at: {out_path}")


if __name__ == "__main__":
    main()
