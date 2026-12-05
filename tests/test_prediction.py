import pandas as pd
import pytest

from database.repository import PredictionRepository
from src.explainability.narrative import build_narrative
from src.features.schema import INPUT_FEATURES, FeatureValidationError
from src.prediction.risk import RiskPolicy


@pytest.mark.parametrize(
    "score,expected",
    [(0.0, "Low Risk"), (0.099, "Low Risk"), (0.10, "Medium Risk"), (0.40, "High Risk"), (0.75, "Critical Risk"), (1.0, "Critical Risk")],
)
def test_risk_boundaries(score, expected):
    assert RiskPolicy().categorise(score) == expected


def test_flagged_transactions_are_never_low_risk():
    assert RiskPolicy().categorise(0.05, flagged=True) == "Medium Risk"


def test_invalid_risk_configuration():
    with pytest.raises(ValueError):
        RiskPolicy(0.5, 0.4, 0.9)
    with pytest.raises(ValueError):
        RiskPolicy().categorise(1.2)


def test_single_prediction_output_and_logging(service, transaction):
    result = service.predict_one(transaction)
    assert 0 <= result["fraud_probability"] <= 1
    assert result["predicted_class"] in (0, 1)
    assert result["recommended_action"]
    explanation = result["explanation"]
    assert explanation["summary"] and explanation["method"]
    assert service.repository.count() == 1


def test_explanation_adds_up(service, transaction):
    row = pd.Series(transaction)
    explanation = service.explainer.explain(row)
    total = explanation["base_value"] + sum(item["contribution"] for item in explanation["contributions"])
    assert total == pytest.approx(explanation["score"], abs=0.02)
    assert len(explanation["contributions"]) == len(INPUT_FEATURES)


def test_narrative_wording():
    item = {"feature": "V14", "value": -8.0, "typical": 0, "typical_low": -2, "typical_high": 2, "contribution": 0.4}
    narrative = build_narrative({"score": 0.9, "contributions": [item]}, True, 0.5, 3)
    assert narrative["summary"].startswith("Flagged")
    assert "(below the usual range) raised the score by 40.0 points" in narrative["factors"][0]


def test_threshold_changes_prediction(service, transaction):
    assert service.score(pd.DataFrame([transaction]), 0.0)["predicted_class"].iloc[0] == 1
    assert service.score(pd.DataFrame([transaction]), 1.0)["predicted_class"].iloc[0] == 0
    with pytest.raises(ValueError):
        service.score(pd.DataFrame([transaction]), 2.0)


def test_batch_prediction_with_labels(service, frame):
    batch = frame.sample(120, random_state=1)
    results = service.predict_batch(batch)
    assert len(results) == 120 and results["prediction_id"].is_unique
    summary = service.monitoring_summary()
    assert summary["performance"]["labelled_rows"] == 120
    assert summary["drift"]["status"] in {"stable", "warning", "alert"}
    assert sum(summary["risk_levels"].values()) == 120


def test_batch_rejects_bad_labels_and_stores_nothing(service, frame):
    with pytest.raises(ValueError):
        service.predict_batch(frame.head(3).assign(Class=5))
    with pytest.raises(FeatureValidationError):
        service.predict_batch(frame.head(3).drop(columns="Amount"))
    assert service.repository.count() == 0


def test_drift_detects_shifted_inputs(service, frame):
    shifted = frame.sample(100, random_state=2).drop(columns="Class")
    shifted["V1"] = shifted["V1"] + 10
    service.predict_batch(shifted)
    report = service.monitoring_summary()["drift"]
    assert next(item for item in report["features"] if item["feature"] == "V1")["level"] == "alert"


def test_drift_needs_enough_rows(service, transaction):
    service.predict_one(transaction, explain=False)
    assert service.monitoring_summary()["drift"]["status"] == "insufficient_data"


def test_database_operations(tmp_path, transaction):
    repository = PredictionRepository(tmp_path / "nested" / "history.db")
    record = {
        "features": {**transaction, "card_number": "4111"}, "source": "test", "fraud_probability": 0.2,
        "predicted_class": 0, "risk_level": "Medium Risk", "threshold": 0.5, "model_name": "m",
    }
    identifiers = repository.add_many([record, record])
    assert identifiers == [1, 2] and repository.count() == 2
    assert repository.history(limit=1)[0]["id"] == 2
    assert repository.set_actual_class(1, 1) and not repository.set_actual_class(99, 1)
    assert "card_number" not in repository.frame()["features_json"].iloc[0]
    reopened = PredictionRepository(tmp_path / "nested" / "history.db")
    assert reopened.count() == 2


def test_database_transaction_rolls_back(tmp_path, transaction):
    repository = PredictionRepository(tmp_path / "history.db")
    good = {
        "features": transaction, "source": "t", "fraud_probability": 0.2, "predicted_class": 0,
        "risk_level": "Low Risk", "threshold": 0.5, "model_name": "m",
    }
    with pytest.raises(Exception):
        repository.add_many([good, {**good, "fraud_probability": 7}])
    assert repository.count() == 0
