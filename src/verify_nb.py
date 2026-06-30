"""
verify_nb.py
============
Sales Prediction using Machine Learning

Purpose:
    Verify execution cells inside notebooks/sales_prediction.ipynb.
"""

import json

NB_PATH = "notebooks/sales_prediction.ipynb"

with open(NB_PATH, encoding="utf-8") as f:
    nb = json.load(f)

code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
executed = [c for c in code_cells if c.get("outputs")]

print("Total cells:", len(nb["cells"]))
print("Code cells:", len(code_cells))
print("Executed code cells with output:", len(executed))

if len(executed) == len(code_cells):
    print("Notebook executed completely with no omissions!")
else:
    print("WARNING: Some code cells lack output results.")
