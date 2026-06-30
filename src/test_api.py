"""
test_api.py
===========
Sales Prediction using Machine Learning

Purpose:
    Programmatically test the FastAPI web endpoints (GET /, POST /predict, POST /predict_batch)
    using FastAPI TestClient, and output the results to outputs/api_test_results.md.

Usage:
    python src/test_api.py

Author: Data Scientist
Date  : June 2025
"""

import sys
import json
from pathlib import Path
from datetime import datetime

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

try:
    from fastapi.testclient import TestClient
    from src.api import app
except ImportError:
    print("fastapi.testclient or app import failed. Install: pip install httpx")
    sys.exit(1)


def test_api_endpoints():
    client = TestClient(app)
    results = []

    print("Testing GET / ...")
    r_root = client.get("/")
    status_root = "PASS" if r_root.status_code == 200 and r_root.json().get("status") == "healthy" else "FAIL"
    results.append({
        "endpoint": "GET /",
        "status": status_root,
        "status_code": r_root.status_code,
        "response": r_root.json()
    })

    print("Testing POST /predict ...")
    payload_single = {"tv": 150.0, "radio": 30.0, "newspaper": 20.0}
    r_pred = client.post("/predict", json=payload_single)
    status_pred = "PASS" if r_pred.status_code == 200 and "predicted_sales" in r_pred.json() else "FAIL"
    results.append({
        "endpoint": "POST /predict",
        "status": status_pred,
        "status_code": r_pred.status_code,
        "response": r_pred.json()
    })

    print("Testing POST /predict_batch ...")
    payload_batch = {
        "inputs": [
            {"tv": 100.0, "radio": 20.0, "newspaper": 10.0},
            {"tv": 200.0, "radio": 40.0, "newspaper": 30.0}
        ]
    }
    r_batch = client.post("/predict_batch", json=payload_batch)
    status_batch = "PASS" if r_batch.status_code == 200 and len(r_batch.json().get("predictions", [])) == 2 else "FAIL"
    results.append({
        "endpoint": "POST /predict_batch",
        "status": status_batch,
        "status_code": r_batch.status_code,
        "response": r_batch.json()
    })

    # Write report
    report_path = PROJECT_ROOT / "outputs" / "api_test_results.md"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# FastAPI Endpoint Testing Report\n")
        f.write(f"> Generated: {ts}\n\n")
        f.write("This report documents the automated testing of the FastAPI endpoints:\n\n")
        f.write("| Endpoint | HTTP Status Code | Result | Details |\n")
        f.write("|---|---|---|---|\n")
        for res in results:
            f.write(f"| `{res['endpoint']}` | {res['status_code']} | {'✅ PASS' if res['status'] == 'PASS' else '❌ FAIL'} | Loaded model: {res['response'].get('model_loaded', 'N/A') or 'Success'} |\n")
        
        f.write("\n### Response Payloads Samples\n")
        for res in results:
            f.write(f"#### {res['endpoint']}\n")
            f.write("```json\n")
            f.write(json.dumps(res["response"], indent=2))
            f.write("\n```\n\n")

    print(f"API testing completed. Saved results to: {report_path}")


if __name__ == "__main__":
    test_api_endpoints()
