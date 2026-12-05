import json
import os

import pandas as pd

from database.repository import PredictionRepository
from src.config import database_path, load_config, model_directory, resolve_path
from src.explainability.explainer import FraudExplainer
from src.explainability.narrative import build_narrative
from src.features.schema import INPUT_FEATURES, TARGET, validate_features
from src.models.persistence import load_bundle
from src.monitoring.drift import drift_report
from src.monitoring.performance import daily_volume, labelled_performance
from src.prediction.risk import LEVELS, RiskPolicy

DISCLAIMER = "Demonstration output from a simulation. No payment network or bank is connected."


class FraudDetectionService:
    def __init__(self, bundle: dict, repository: PredictionRepository, config: dict, threshold: float | None = None):
        self.bundle = bundle
        self.repository = repository
        self.config = config
        self.threshold = float(bundle["threshold"] if threshold is None else threshold)
        if not 0 <= self.threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        self.policy = RiskPolicy(**config["risk"])
        self.explainer = FraudExplainer(
            bundle["model"], bundle["background"], config["explainability"]["permutations"], config["seed"]
        )

    @classmethod
    def from_config(cls, config: dict | None = None) -> "FraudDetectionService":
        config = config or load_config()
        bundle = load_bundle(model_directory(config) / "final_model.joblib")
        override = os.getenv("FRAUD_THRESHOLD")
        return cls(
            bundle,
            PredictionRepository(database_path(config)),
            config,
            threshold=float(override) if override else None,
        )

    @property
    def metadata(self) -> dict:
        return self.bundle["metadata"]

    def score(self, frame: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        features = validate_features(frame)
        limit = self.threshold if threshold is None else float(threshold)
        if not 0 <= limit <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        scores = self.bundle["model"].predict_score(features)
        flagged = scores >= limit
        levels = [self.policy.categorise(float(score), bool(flag)) for score, flag in zip(scores, flagged)]
        return pd.DataFrame(
            {
                "fraud_probability": scores,
                "predicted_class": flagged.astype(int),
                "prediction": ["Suspected fraud" if flag else "Legitimate" for flag in flagged],
                "risk_level": levels,
                "recommended_action": [self.policy.action(level) for level in levels],
            }
        )

    def _records(self, features: pd.DataFrame, results: pd.DataFrame, source: str, threshold: float, labels=None):
        records = []
        for position, (row, result) in enumerate(zip(features.to_dict("records"), results.to_dict("records"))):
            records.append(
                {
                    "features": row,
                    "source": source,
                    "fraud_probability": float(result["fraud_probability"]),
                    "predicted_class": int(result["predicted_class"]),
                    "risk_level": result["risk_level"],
                    "threshold": threshold,
                    "model_name": self.metadata["model_name"],
                    "actual_class": None if labels is None else int(labels[position]),
                }
            )
        return records

    def explain(self, features: dict, threshold: float | None = None) -> dict:
        limit = self.threshold if threshold is None else threshold
        row = validate_features(pd.DataFrame([features])).iloc[0]
        explanation = self.explainer.explain(row)
        narrative = build_narrative(
            explanation, explanation["score"] >= limit, limit, self.config["explainability"]["top_features"]
        )
        return {
            "method": explanation["method"],
            "base_value": explanation["base_value"],
            "summary": narrative["summary"],
            "factors": narrative["factors"],
            "contributions": explanation["contributions"][: self.config["explainability"]["top_features"]],
        }

    def predict_one(self, features: dict, explain: bool = True, source: str = "api", threshold: float | None = None) -> dict:
        limit = self.threshold if threshold is None else threshold
        frame = validate_features(pd.DataFrame([features]))
        results = self.score(frame, limit)
        identifier = self.repository.add_many(self._records(frame, results, source, limit))[0]
        response = results.iloc[0].to_dict()
        response["predicted_class"] = int(response["predicted_class"])
        response["fraud_probability"] = float(response["fraud_probability"])
        response.update(
            prediction_id=identifier,
            threshold=limit,
            model_name=self.metadata["model_name"],
            explanation=self.explain(features, limit) if explain else None,
            disclaimer=DISCLAIMER,
        )
        return response

    def predict_batch(self, frame: pd.DataFrame, source: str = "batch", threshold: float | None = None) -> pd.DataFrame:
        limit = self.threshold if threshold is None else threshold
        features = validate_features(frame)
        labels = None
        if TARGET in frame.columns:
            parsed = pd.to_numeric(frame[TARGET], errors="coerce")
            if parsed.isna().any() or not parsed.isin([0, 1]).all():
                raise ValueError("When a Class column is present it must contain only 0 or 1.")
            labels = parsed.astype(int).to_numpy()
        results = self.score(features, limit)
        identifiers = self.repository.add_many(self._records(features, results, source, limit, labels))
        results.insert(0, "prediction_id", identifiers)
        return results

    def monitoring_summary(self, limit: int = 5000) -> dict:
        history = self.repository.frame(limit)
        if history.empty:
            features = pd.DataFrame(columns=INPUT_FEATURES)
            scores = []
        else:
            features = pd.DataFrame([json.loads(value) for value in history["features_json"]])
            scores = history["fraud_probability"]
        counts = history["risk_level"].value_counts() if not history.empty else {}
        return {
            "total_predictions": self.repository.count(),
            "window_rows": int(len(history)),
            "flagged": int(history["predicted_class"].sum()) if not history.empty else 0,
            "risk_levels": {level: int(counts.get(level, 0)) for level in LEVELS},
            "daily_volume": daily_volume(history).to_dict("records"),
            "performance": labelled_performance(history),
            "drift": drift_report(self.bundle["reference"], features, scores, self.config["monitoring"]),
        }


def load_evaluation(config: dict) -> dict | None:
    path = resolve_path(config["paths"]["report_directory"]) / "evaluation.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
