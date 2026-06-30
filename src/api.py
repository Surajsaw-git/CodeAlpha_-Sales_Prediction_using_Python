"""
api.py
======
Sales Prediction using Machine Learning

Purpose:
    FastAPI Web Service for predicting sales based on marketing budgets.

Usage:
    uvicorn src.api:app --host 0.0.0.0 --port 8000

Author: Data Scientist
Date  : June 2025
"""

import sys
import logging
from pathlib import Path
from typing import List
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Config paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.predict import predict_sales, predict_what_if, load_model_artifacts

app = FastAPI(
    title="Sales Prediction API",
    description="Production-grade API for predicting sales from advertising spends.",
    version="1.0.0"
)

logger = logging.getLogger("api")


# ===========================================================================
# PYDANTIC SCHEMAS
# ===========================================================================

class BudgetInput(BaseModel):
    tv: float = Field(..., ge=0, example=150.0, description="TV advertising budget (thousands)")
    radio: float = Field(..., ge=0, example=30.0, description="Radio advertising budget (thousands)")
    newspaper: float = Field(..., ge=0, example=20.0, description="Newspaper advertising budget (thousands)")


class WhatIfInput(BaseModel):
    tv: float = Field(..., ge=0, example=150.0)
    radio: float = Field(..., ge=0, example=30.0)
    newspaper: float = Field(..., ge=0, example=20.0)
    delta_tv: float = Field(0.0, example=0.20, description="Percent change in TV spend (+0.20 = +20%)")
    delta_radio: float = Field(0.0, example=-0.10, description="Percent change in Radio spend (-0.10 = -10%)")
    delta_newspaper: float = Field(0.0, example=0.0)


class BatchInput(BaseModel):
    inputs: List[BudgetInput]


# ===========================================================================
# ENDPOINTS
# ===========================================================================

@app.get("/")
def read_root():
    """Health check returning API metadata."""
    try:
        model, _ = load_model_artifacts()
        status = "healthy"
        model_name = model.named_steps["regressor"].__class__.__name__
    except Exception as e:
        status = f"unhealthy: {e}"
        model_name = "unknown"

    return {
        "status": status,
        "app_title": app.title,
        "model_loaded": model_name,
        "version": app.version,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/predict")
def predict_single(item: BudgetInput):
    """Predict sales for a single budget configuration."""
    budgets = {
        "TV": item.tv,
        "Radio": item.radio,
        "Newspaper": item.newspaper
    }
    try:
        res = predict_sales(budgets)
        return res
    except Exception as e:
        logger.error(f"Single prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_whatif")
def predict_scenario(item: WhatIfInput):
    """Perform What-if analysis comparing baseline budgets vs a modified allocation scenario."""
    budgets = {
        "TV": item.tv,
        "Radio": item.radio,
        "Newspaper": item.newspaper
    }
    try:
        res = predict_what_if(budgets, item.delta_tv, item.delta_radio, item.delta_newspaper)
        return res
    except Exception as e:
        logger.error(f"What-if prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_batch")
def predict_batch(payload: BatchInput):
    """Predict sales for multiple budget configurations in a single batch request."""
    results = []
    for item in payload.inputs:
        budgets = {
            "TV": item.tv,
            "Radio": item.radio,
            "Newspaper": item.newspaper
        }
        try:
            res = predict_sales(budgets)
            results.append(res)
        except Exception as e:
            logger.error(f"Batch item prediction failed: {e}")
            results.append({"error": str(e)})

    return {"predictions": results, "count": len(results)}
