import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from src.data.loader import Dataset
from src.evaluation import plots
from src.evaluation.metrics import bootstrap_interval, curve_points, evaluate, threshold_metrics
from src.evaluation.report import write_reports
from src.evaluation.thresholds import choose_threshold, threshold_table
from src.explainability.explainer import FraudExplainer
from src.features.schema import INPUT_FEATURES, TARGET
from src.models.anomaly import train_isolation_forest
from src.models.persistence import save_bundle
from src.models.registry import model_specs
from src.models.tuning import tune_and_fit
from src.monitoring.drift import build_reference
from src.preprocessing.split import split_dataset

ANOMALY_KEY = "isolation_forest"


def _expected_cost(metrics: dict, settings: dict) -> float:
    return (
        metrics["false_negatives"] * settings["false_negative_cost"]
        + metrics["false_positives"] * settings["false_positive_cost"]
    )


def select_model(results: dict, config: dict) -> tuple[str, str]:
    supervised = {key: value for key, value in results.items() if key != ANOMALY_KEY}
    best = max(value["validation"]["pr_auc"] for value in supervised.values())
    tolerance = config["selection"]["tolerance"]
    close = [key for key, value in supervised.items() if best - value["validation"]["pr_auc"] <= tolerance]
    chosen = min(
        close,
        key=lambda key: (
            _expected_cost(supervised[key]["validation"], config["threshold"]),
            -supervised[key]["validation"]["pr_auc"],
        ),
    )
    if len(close) == 1:
        return chosen, (
            f"It has the highest validation PR-AUC ({best:.4f}) among the supervised models, "
            f"and no other model is within {tolerance} of it."
        )
    reason = (
        f"Its validation PR-AUC of {supervised[chosen]['validation']['pr_auc']:.4f} is within "
        f"{tolerance} of the best ({best:.4f}) and, among the {len(close)} model(s) in that band, "
        f"it has the lowest validation error cost (missed fraud weighted "
        f"{config['threshold']['false_negative_cost']:g}, false alert "
        f"{config['threshold']['false_positive_cost']:g})."
    )
    return chosen, reason


def _example_sample(features: pd.DataFrame, target: pd.Series, scores: np.ndarray) -> dict:
    ordered = pd.Series(scores, index=features.index)
    legitimate = ordered[target == 0].sort_values()
    fraud = ordered[target == 1].sort_values()
    picks = {
        "Typical legitimate example": legitimate.index[len(legitimate) // 2],
        "Borderline example": ordered.sort_values().index[-int(target.sum()) - 1],
        "High scoring fraud example": fraud.index[-1],
    }
    return {name: {column: float(features.loc[index, column]) for column in INPUT_FEATURES} for name, index in picks.items()}


def _write_samples(splits, scores: np.ndarray, directory: Path, config: dict, source: str) -> None:
    rng_seed = config["seed"]
    test = splits.x_test.assign(**{TARGET: splits.y_test})
    fraud = test[test[TARGET] == 1].head(10)
    legitimate = test[test[TARGET] == 0].sample(min(190, int((test[TARGET] == 0).sum())), random_state=rng_seed)
    batch = pd.concat([fraud, legitimate]).sample(frac=1, random_state=rng_seed)
    directory.mkdir(parents=True, exist_ok=True)
    batch.to_csv(directory / "sample_batch_labelled.csv", index=False)
    batch.drop(columns=TARGET).to_csv(directory / "sample_batch.csv", index=False)
    examples = {"data_source": source, "examples": _example_sample(splits.x_test, splits.y_test, scores)}
    (directory / "example_transactions.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")


def train_pipeline(
    dataset: Dataset,
    config: dict,
    model_directory: Path,
    report_directory: Path,
    sample_directory: Path,
    only: list[str] | None = None,
    log=print,
) -> dict:
    started = time.perf_counter()
    seed = config["seed"]
    model_directory.mkdir(parents=True, exist_ok=True)
    report_directory.mkdir(parents=True, exist_ok=True)
    splits = split_dataset(
        dataset.frame, config["split"]["validation_size"], config["split"]["test_size"], seed
    )
    log(f"Splits: {splits.describe()} duplicates removed: {splits.duplicates_removed}")

    specs, skipped = model_specs(seed)
    if only:
        specs = [spec for spec in specs if spec.key in only]
    if not specs:
        raise ValueError("No supervised models selected.")

    models, results = {}, {}
    candidates = [(spec.key, spec.title, spec) for spec in specs]
    candidates.append((ANOMALY_KEY, "Isolation Forest", None))
    for key, title, spec in candidates:
        step = time.perf_counter()
        if spec is None:
            model = train_isolation_forest(splits.x_train, seed)
            details = {"params": {"n_estimators": 200}, "strategy": "unsupervised", "cv_pr_auc": None, "cv_std": None, "trials": []}
        else:
            model, details = tune_and_fit(spec, splits.x_train, splits.y_train, config)
        probabilistic = spec is not None
        validation_scores = model.predict_score(splits.x_validation)
        threshold = choose_threshold(splits.y_validation, validation_scores, config["threshold"])
        test_scores = model.predict_score(splits.x_test)
        models[key] = model
        results[key] = {
            "title": title,
            **details,
            "validation": evaluate(splits.y_validation, validation_scores, threshold, probabilistic),
            "test": evaluate(splits.y_test, test_scores, threshold, probabilistic),
            "test_pr_auc_interval": bootstrap_interval(splits.y_test, test_scores, seed),
            "curves": curve_points(splits.y_test.to_numpy(), test_scores),
            "fit_seconds": time.perf_counter() - step,
        }
        log(
            f"{title:32s} val PR-AUC {results[key]['validation']['pr_auc']:.4f} "
            f"test PR-AUC {results[key]['test']['pr_auc']:.4f} ({results[key]['fit_seconds']:.0f}s)"
        )

    selected, reason = select_model(results, config)
    model = models[selected]
    threshold = results[selected]["validation"]["threshold"]
    log(f"Selected: {results[selected]['title']} at threshold {threshold:.4f}")

    background = splits.x_train.sample(
        min(config["explainability"]["background_rows"], len(splits.x_train)), random_state=seed
    )
    reference_rows = splits.x_train.sample(min(5000, len(splits.x_train)), random_state=seed)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata = {
        "model_name": results[selected]["title"],
        "trained_at": trained_at,
        "data_source": dataset.source,
        "data_description": dataset.description,
        "imbalance_strategy": results[selected]["strategy"],
        "parameters": results[selected]["params"],
        "input_features": INPUT_FEATURES,
        "splits": splits.describe(),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    for key, candidate in models.items():
        save_bundle(
            {
                "model": candidate,
                "model_key": key,
                "threshold": results[key]["validation"]["threshold"],
                "background": background,
                "reference": None,
                "metadata": {**metadata, "model_name": results[key]["title"], "parameters": results[key]["params"], "imbalance_strategy": results[key]["strategy"]},
            },
            model_directory / f"{key}.joblib",
        )
    save_bundle(
        {
            "model": model,
            "model_key": selected,
            "threshold": threshold,
            "background": background,
            "reference": build_reference(reference_rows, model.predict_score(reference_rows)),
            "metadata": metadata,
        },
        model_directory / "final_model.joblib",
    )

    validation_scores = model.predict_score(splits.x_validation)
    table = threshold_table(splits.y_validation, validation_scores, config["threshold"])
    examples = [
        threshold_metrics(splits.y_validation, validation_scores, value)
        for value in sorted({0.02, 0.10, 0.25, 0.50, 0.75, 0.90, round(threshold, 4)})
    ]

    log("Computing feature importance")
    importance_result = permutation_importance(
        _ScoreEstimator(model),
        splits.x_validation,
        splits.y_validation,
        scoring=lambda estimator, x, y: average_precision_score(y, estimator.predict_proba(x)[:, 1]),
        n_repeats=3,
        random_state=seed,
    )
    importance = dict(zip(INPUT_FEATURES, map(float, importance_result.importances_mean)))
    explainer = FraudExplainer(model, background, config["explainability"]["permutations"], seed)
    flagged = splits.x_test[model.predict_score(splits.x_test) >= threshold].head(20)
    explained = pd.concat([flagged, splits.x_test.sample(min(40, len(splits.x_test)), random_state=seed)])
    shapley = explainer.global_importance(explained)

    evaluation = {
        "data_source": dataset.source,
        "data_description": dataset.description,
        "trained_at": trained_at,
        "training_seconds": time.perf_counter() - started,
        "splits": splits.describe(),
        "duplicates_removed": splits.duplicates_removed,
        "threshold_settings": config["threshold"],
        "selected_model": selected,
        "selection_reason": reason,
        "baseline_accuracy": float(1 - splits.y_test.mean()),
        "threshold_examples": examples,
        "skipped_models": skipped,
        "permutation_importance": importance,
        "shapley_importance": shapley,
        "shapley_rows": int(len(explained)),
        "models": results,
    }
    (report_directory / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    label = dataset.source
    plots.plot_curves(results, report_directory, float(splits.y_test.mean()), label)
    plots.plot_confusion_matrices(results, report_directory)
    plots.plot_comparison(results, report_directory)
    plots.plot_importance(
        importance, report_directory / "feature_importance.png",
        f"Permutation importance - {results[selected]['title']}", "Drop in validation PR-AUC",
    )
    plots.plot_importance(
        shapley, report_directory / "shapley_importance.png",
        f"Mean absolute Shapley value ({len(explained)} transactions)", "Mean |contribution| to score",
    )
    plots.plot_threshold_tradeoff(table, threshold, report_directory / "threshold_tradeoff.png")
    table.to_csv(report_directory / "threshold_analysis_validation.csv", index=False)
    write_reports(evaluation, report_directory)
    samples = sample_directory if dataset.is_synthetic else sample_directory / "local_only"
    _write_samples(splits, model.predict_score(splits.x_test), samples, config, dataset.source)
    return evaluation


class _ScoreEstimator:
    def __init__(self, model):
        self.model = model

    def fit(self, features, target=None):
        return self

    def predict_proba(self, features):
        scores = self.model.predict_score(features)
        return np.column_stack([1 - scores, scores])

    def __sklearn_is_fitted__(self):
        return True
