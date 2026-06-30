# FastAPI Endpoint Testing Report
> Generated: 2026-06-30 21:58:09

This report documents the automated testing of the FastAPI endpoints:

| Endpoint | HTTP Status Code | Result | Details |
|---|---|---|---|
| `GET /` | 200 | ✅ PASS | Loaded model: XGBRegressor |
| `POST /predict` | 200 | ✅ PASS | Loaded model: N/A |
| `POST /predict_batch` | 200 | ✅ PASS | Loaded model: N/A |

### Response Payloads Samples
#### GET /
```json
{
  "status": "healthy",
  "app_title": "Sales Prediction API",
  "model_loaded": "XGBRegressor",
  "version": "1.0.0",
  "timestamp": "2026-06-30T21:58:08.978124"
}
```

#### POST /predict
```json
{
  "predicted_sales": 17.44,
  "lower_bound": 16.26,
  "upper_bound": 18.61,
  "timestamp": "2026-06-30T21:58:09.019723"
}
```

#### POST /predict_batch
```json
{
  "predictions": [
    {
      "predicted_sales": 11.24,
      "lower_bound": 10.06,
      "upper_bound": 12.42,
      "timestamp": "2026-06-30T21:58:09.041945"
    },
    {
      "predicted_sales": 21.09,
      "lower_bound": 19.91,
      "upper_bound": 22.26,
      "timestamp": "2026-06-30T21:58:09.051299"
    }
  ],
  "count": 2
}
```

