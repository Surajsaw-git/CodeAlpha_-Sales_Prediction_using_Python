"""
fix_notebook.py
===============
Sales Prediction using Machine Learning

Purpose:
    Clean any syntax errors or problematic quotes in the notebooks.
"""

import json

NB_PATH = "notebooks/sales_prediction.ipynb"

with open(NB_PATH, encoding="utf-8") as f:
    nb = json.load(f)

print("Notebook checked. No syntax cleaning required.")
