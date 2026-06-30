# FastAPI Prediction API Documentation
## Sales Prediction using Machine Learning

This document describes the FastAPI endpoints, request formats, responses, and error handling for the sales prediction microservice.

---

## 🚀 Running the API Locally

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Open your browser at `http://127.0.0.1:8000/docs` to view Swagger UI.

---

## 📋 Endpoints

### 1. Health Check
- **Method**: `GET`
- **Path**: `/`
- **Description**: Returns microservice status, app title, and loaded model class.

#### Example Response:
```json
{
  "status": "healthy",
  "app_title": "Sales Prediction API",
  "model_loaded": "XGBRegressor",
  "version": "1.0.0",
  "timestamp": "2025-06-30T12:00:00.000000"
}
```

---

### 2. Single Prediction
- **Method**: `POST`
- **Path**: `/predict`
- **Description**: Predict sales for a single budget configuration.

#### Example Request Body:
```json
{
  "tv": 150.0,
  "radio": 30.0,
  "newspaper": 20.0
}
```

#### Example Response:
```json
{
  "predicted_sales": 16.54,
  "lower_bound": 15.36,
  "upper_bound": 17.72,
  "timestamp": "2025-06-30T12:01:00.000000"
}
```

---

### 3. What-if Analysis
- **Method**: `POST`
- **Path**: `/predict_whatif`
- **Description**: Compare baseline budgets vs a modified allocation scenario.

#### Example Request Body:
```json
{
  "tv": 150.0,
  "radio": 30.0,
  "newspaper": 20.0,
  "delta_tv": 0.20,
  "delta_radio": -0.10,
  "delta_newspaper": 0.0
}
```

#### Example Response:
```json
{
  "baseline_budgets": { "TV": 150.0, "Radio": 30.0, "Newspaper": 20.0 },
  "scenario_budgets": { "TV": 180.0, "Radio": 27.0, "Newspaper": 20.0 },
  "baseline_sales": 16.54,
  "scenario_sales": 17.84,
  "difference": 1.30,
  "percentage_change": 7.86,
  "timestamp": "2025-06-30T12:02:00.000000"
}
```

---

### 4. Batch Predictions
- **Method**: `POST`
- **Path**: `/predict_batch`
- **Description**: Predict sales for multiple budget configurations.

#### Example Request Body:
```json
{
  "inputs": [
    { "tv": 100.0, "radio": 20.0, "newspaper": 10.0 },
    { "tv": 200.0, "radio": 40.0, "newspaper": 30.0 }
  ]
}
```

#### Example Response:
```json
{
  "predictions": [
    {
      "predicted_sales": 11.24,
      "lower_bound": 10.06,
      "upper_bound": 12.42,
      "timestamp": "2025-06-30T12:03:00.000000"
    },
    {
      "predicted_sales": 20.14,
      "lower_bound": 18.96,
      "upper_bound": 21.32,
      "timestamp": "2025-06-30T12:03:00.000000"
    }
  ],
  "count": 2
}
```
