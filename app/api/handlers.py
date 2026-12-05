import logging
import os
import secrets

import pandas as pd

from src import __version__
from src.config import load_config
from src.models.persistence import ModelNotAvailableError
from src.prediction.service import FraudDetectionService, load_evaluation

logger = logging.getLogger("fraud_api")

TITLE = "Credit Card Fraud Detection API"
DESCRIPTION = "Local demonstration API. It is not connected to any payment network or bank."
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
ENDPOINTS = [
    "GET /", "GET /health", "GET /model-info", "GET /metrics", "POST /predict",
    "POST /predict-batch", "GET /prediction-history", "POST /feedback", "GET /monitoring",
]


class ApiError(Exception):
    def __init__(self, status: int, message: str, details: list | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.details = details

    def body(self) -> dict:
        payload = {"error": {"status": self.status, "message": self.message}}
        if self.details:
            payload["error"]["details"] = self.details
        return payload


class ApiState:
    def __init__(self, config: dict | None = None, service: FraudDetectionService | None = None):
        self.config = config or load_config()
        self.service = service
        self.load_error = None
        if service is None:
            try:
                self.service = FraudDetectionService.from_config(self.config)
            except ModelNotAvailableError as error:
                logger.error("%s", error)
                self.load_error = "Model is not available. Run the training script and restart."

    def require_service(self) -> FraudDetectionService:
        if self.service is None:
            raise ApiError(503, self.load_error)
        return self.service

    def check_key(self, provided: str | None) -> None:
        expected = os.getenv("FRAUD_API_KEY")
        if expected and not secrets.compare_digest((provided or "").encode(), expected.encode()):
            raise ApiError(401, "A valid X-API-Key header is required.")

    def check_size(self, content_length: int) -> None:
        if content_length > self.config["api"]["max_body_bytes"]:
            raise ApiError(413, "Request body is too large.")

    def root(self) -> dict:
        return {"name": TITLE, "version": __version__, "description": DESCRIPTION, "endpoints": ENDPOINTS}

    def health(self) -> dict:
        loaded = self.service is not None
        return {"status": "ok" if loaded else "degraded", "model_loaded": loaded}

    def model_info(self) -> dict:
        service = self.require_service()
        return {
            **service.metadata,
            "threshold": service.threshold,
            "risk_thresholds": self.config["risk"],
            "explanation_library_available": service.explainer.use_library,
        }

    def metrics(self) -> dict:
        service = self.require_service()
        evaluation = load_evaluation(self.config)
        if evaluation is None or evaluation["trained_at"] != service.metadata["trained_at"]:
            raise ApiError(404, "No evaluation report matches the loaded model. Run training again.")
        return {
            "data_source": evaluation["data_source"],
            "data_description": evaluation["data_description"],
            "selected_model": evaluation["selected_model"],
            "models": {
                key: {"title": value["title"], "validation": value["validation"], "test": value["test"]}
                for key, value in evaluation["models"].items()
            },
        }

    def predict(self, request) -> dict:
        service = self.require_service()
        return service.predict_one(request.transaction.model_dump(), explain=request.explain)

    def predict_batch(self, request) -> dict:
        service = self.require_service()
        maximum = self.config["api"]["max_batch_size"]
        if len(request.transactions) > maximum:
            raise ApiError(413, f"A batch may contain at most {maximum} transactions.")
        frame = pd.DataFrame([item.model_dump() for item in request.transactions])
        results = service.predict_batch(frame, source="api-batch")
        return {
            "count": len(results),
            "flagged": int(results["predicted_class"].sum()),
            "results": results.to_dict("records"),
        }

    def history(self, limit: int, offset: int) -> dict:
        if not 1 <= limit <= 500 or offset < 0:
            raise ApiError(422, "limit must be 1 to 500 and offset must not be negative.")
        repository = self.require_service().repository
        return {"total": repository.count(), "limit": limit, "offset": offset, "items": repository.history(limit, offset)}

    def feedback(self, request) -> dict:
        repository = self.require_service().repository
        if not repository.set_actual_class(request.prediction_id, request.actual_class):
            raise ApiError(404, "Prediction not found.")
        return {"prediction_id": request.prediction_id, "actual_class": request.actual_class}

    def monitoring(self) -> dict:
        return self.require_service().monitoring_summary()
