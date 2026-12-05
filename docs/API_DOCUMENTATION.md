# API Documentation

Base URL: `http://127.0.0.1:8000`. Start with `python -m scripts.serve_api`. The script uses FastAPI when installed (interactive docs at `/docs`) and otherwise a Starlette server with the same routes and schemas (no `/docs`). `--fallback` forces the latter.

The examples below were captured from the Starlette server. The FastAPI app has not been executed; verify it with `test.bat`.

## Authentication

Set `FRAUD_API_KEY` to require an `X-API-Key` header on `/predict`, `/predict-batch`, `/prediction-history`, `/feedback` and `/monitoring`.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /` | Name, version and endpoint list |
| `GET /health` | `{"status": "ok", "model_loaded": true}`, or `degraded` without a model |
| `GET /model-info` | Model, training data, parameters, threshold, risk bands |
| `GET /metrics` | Validation and test metrics of every model for the loaded training run |
| `POST /predict` | Score one transaction |
| `POST /predict-batch` | Score 1 to 1000 transactions |
| `GET /prediction-history?limit=100&offset=0` | Stored predictions, newest first (limit 1 to 500) |
| `POST /feedback` | Record the actual outcome of a prediction |
| `GET /monitoring` | Volume, risk bands, labelled performance and drift |

## Transaction object

All 30 fields are required: `Time` (0 or more), `Amount` (0 or more), `V1` to `V28` (between -1000 and 1000). Other fields are rejected. A complete request is in `docs/example_request.json`.

## POST /predict

Request:

```json
{"transaction": {"Time": 32649, "Amount": 12.5, "V1": -1.48, "...": "V2 to V28"}, "explain": true}
```

Response (shortened to three factors and one contribution):

```json
{
  "fraud_probability": 0.9967913806657743,
  "predicted_class": 1,
  "prediction": "Suspected fraud",
  "risk_level": "Critical Risk",
  "recommended_action": "Hold immediately and escalate to a fraud analyst.",
  "prediction_id": 5,
  "threshold": 0.061478034462575604,
  "model_name": "Logistic Regression",
  "explanation": {
    "method": "Sampled Shapley values (built-in estimator)",
    "base_value": 0.011362429393442196,
    "summary": "Flagged as suspicious: the model score of 99.7% is at or above the review threshold of 6.1%. The main factors pushing the score up were V17, V14, V12.",
    "factors": [
      "Anonymised component V17 = -5.61 (below the usual range) raised the score by 29.3 points.",
      "Anonymised component V14 = -5.52 (below the usual range) raised the score by 24.5 points.",
      "Anonymised component V12 = -4.96 (below the usual range) raised the score by 10.6 points."
    ],
    "contributions": [
      {"feature": "V17", "value": -5.614556, "typical": 0.1602235, "typical_low": -2.36887485, "typical_high": 2.0956508, "contribution": 0.2934299357331394}
    ]
  },
  "disclaimer": "Demonstration output from a simulation. No payment network or bank is connected."
}
```

## POST /predict-batch

Request: `{"transactions": [ {...}, {...} ]}`. Response: `count`, `flagged` and `results`, each with `prediction_id`, `fraud_probability`, `predicted_class`, `prediction`, `risk_level` and `recommended_action`. Batch responses carry no explanations.

## GET /prediction-history

```json
{"total": 5, "limit": 1, "offset": 0, "items": [{"id": 5, "created_at": "2026-12-04T07:36:23+00:00", "source": "api", "transaction_time": 172512.0, "amount": 3.45, "fraud_probability": 0.9967913806657743, "predicted_class": 1, "risk_level": "Critical Risk", "threshold": 0.061478034462575604, "model_name": "Logistic Regression", "actual_class": null}]}
```

## POST /feedback

`{"prediction_id": 1, "actual_class": 0}` returns the same object.

## Errors

```json
{"error": {"status": 422, "message": "Request validation failed.", "details": [{"field": "transaction.Amount", "message": "Field required"}]}}
```

| Status | Cause |
| --- | --- |
| 401 | Missing or wrong API key |
| 404 | Unknown route or prediction, or no matching evaluation report |
| 405 | Method not allowed |
| 411 | POST without Content-Length (FastAPI app) |
| 413 | Body or batch too large |
| 422 | Invalid input |
| 500 | Unexpected error; details are logged, not returned |
| 503 | No loadable model |
