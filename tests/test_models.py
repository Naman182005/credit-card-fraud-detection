import json

import numpy as np
import pytest

from src.evaluation.metrics import curve_points, evaluate, threshold_metrics
from src.evaluation.thresholds import choose_threshold
from src.explainability.explainer import sampled_shapley
from src.features.schema import INPUT_FEATURES
from src.models.persistence import ModelNotAvailableError, load_bundle
from src.models.train import select_model


def test_threshold_metrics_by_hand():
    result = threshold_metrics([0, 0, 0, 0, 1, 1], [0.1, 0.2, 0.7, 0.1, 0.9, 0.3], 0.5)
    assert (result["true_positives"], result["false_positives"], result["false_negatives"]) == (1, 1, 1)
    assert result["specificity"] == pytest.approx(0.75)
    assert result["false_positive_rate"] == pytest.approx(0.25)
    assert result["false_negative_rate"] == pytest.approx(0.5)
    assert result["balanced_accuracy"] == pytest.approx(0.625)


def test_accuracy_hides_a_useless_model():
    target = np.array([0] * 99 + [1])
    result = evaluate(target, np.zeros(100), 0.5)
    assert result["accuracy"] == 0.99 and result["recall"] == 0.0


def test_threshold_strategies():
    rng = np.random.default_rng(1)
    target = np.array([0] * 500 + [1] * 25)
    scores = np.concatenate([rng.beta(1, 8, 500), rng.beta(5, 3, 25)])
    settings = {"strategy": "cost", "beta": 2, "false_negative_cost": 100, "false_positive_cost": 1, "minimum_recall": 0.9}
    expensive_misses = choose_threshold(target, scores, settings)
    cheap_misses = choose_threshold(target, scores, {**settings, "false_negative_cost": 1})
    assert expensive_misses < cheap_misses
    recall_bound = choose_threshold(target, scores, {**settings, "strategy": "minimum_recall"})
    assert threshold_metrics(target, scores, recall_bound)["recall"] >= 0.9
    with pytest.raises(ValueError):
        choose_threshold(target, scores, {**settings, "strategy": "accuracy"})


def test_selection_ignores_anomaly_model_and_accuracy():
    def entry(pr_auc, misses, accuracy):
        return {"validation": {"pr_auc": pr_auc, "false_negatives": misses, "false_positives": 0, "accuracy": accuracy}}

    config = {"selection": {"tolerance": 0.005}, "threshold": {"false_negative_cost": 50, "false_positive_cost": 1}}
    results = {"a": entry(0.70, 2, 0.90), "b": entry(0.50, 0, 0.999), "isolation_forest": entry(0.99, 0, 1.0)}
    assert select_model(results, config)[0] == "a"


def test_training_produces_models_and_reports(trained, workspace):
    assert set(trained["models"]) == {"logistic_regression", "decision_tree", "isolation_forest"}
    assert trained["selected_model"] != "isolation_forest"
    for name in (
        "evaluation.json", "model_comparison.csv", "model_evaluation_report.md", "roc_curves.png",
        "precision_recall_curves.png", "confusion_matrices.png", "model_comparison.png",
        "feature_importance.png", "shapley_importance.png",
    ):
        assert (workspace / "reports" / name).is_file(), name
    stored = json.loads((workspace / "reports" / "evaluation.json").read_text(encoding="utf-8"))
    final = stored["models"][stored["selected_model"]]
    assert final["test"]["pr_auc"] > 0.3
    assert stored["splits"]["test"]["rows"] < stored["splits"]["train"]["rows"]


def test_saved_models_load_and_score(trained, workspace, frame):
    for key in trained["models"]:
        loaded = load_bundle(workspace / "models" / f"{key}.joblib")
        scores = loaded["model"].predict_score(frame[INPUT_FEATURES].head(20))
        assert scores.shape == (20,)
        assert ((scores >= 0) & (scores <= 1)).all()


def test_model_loading_errors(tmp_path):
    with pytest.raises(ModelNotAvailableError):
        load_bundle(tmp_path / "none.joblib")
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not a model")
    with pytest.raises(ModelNotAvailableError):
        load_bundle(corrupt)


def test_sampled_shapley_is_exact_for_a_linear_function():
    weights = np.array([2.0, -1.0, 0.5, 0.0])
    background = np.random.default_rng(0).normal(size=(10, 4))
    instance = np.array([1.0, 2.0, -3.0, 4.0])
    values, base = sampled_shapley(lambda x: x @ weights, instance, background, 20, 1)
    assert values == pytest.approx(weights * (instance - background.mean(axis=0)))
    assert values.sum() + base == pytest.approx(instance @ weights)


def test_curve_thinning_keeps_every_recall_step():
    rng = np.random.default_rng(3)
    target = np.array([0] * 5000 + [1] * 40)
    scores = np.concatenate([rng.random(5000), rng.random(40) ** 0.2])
    curves = curve_points(target, scores, points=50)
    assert len({round(value, 6) for value in curves["recall"]}) == 41
    assert len({round(value, 6) for value in curves["tpr"]}) == 41
