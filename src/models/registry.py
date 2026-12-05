import importlib
from dataclasses import dataclass
from typing import Callable

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


@dataclass
class ModelSpec:
    key: str
    title: str
    factory: Callable
    grid: dict


def _optional(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def model_specs(seed: int) -> tuple[list[ModelSpec], dict]:
    specs = [
        ModelSpec(
            "logistic_regression",
            "Logistic Regression",
            lambda **params: LogisticRegression(max_iter=2000, random_state=seed, **params),
            {"C": [0.01, 0.1, 1.0]},
        ),
        ModelSpec(
            "decision_tree",
            "Decision Tree",
            lambda **params: DecisionTreeClassifier(random_state=seed, **params),
            {"max_depth": [4, 6, 10], "min_samples_leaf": [5, 25]},
        ),
        ModelSpec(
            "random_forest",
            "Random Forest",
            lambda **params: RandomForestClassifier(n_jobs=-1, random_state=seed, **params),
            {"n_estimators": [150], "max_depth": [10, None], "min_samples_leaf": [2, 5]},
        ),
        ModelSpec(
            "gradient_boosting",
            "Gradient Boosting (histogram)",
            lambda **params: HistGradientBoostingClassifier(
                random_state=seed, early_stopping=False, **params
            ),
            {"learning_rate": [0.03, 0.1], "max_iter": [150], "max_leaf_nodes": [15, 31], "l2_regularization": [1.0]},
        ),
    ]
    skipped = {}
    xgboost = _optional("xgboost")
    if xgboost is None:
        skipped["xgboost"] = "XGBoost is not installed in the training environment."
    else:
        specs.append(
            ModelSpec(
                "xgboost",
                "XGBoost",
                lambda **params: xgboost.XGBClassifier(
                    eval_metric="aucpr", tree_method="hist", random_state=seed, n_jobs=-1, **params
                ),
                {"n_estimators": [200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
            )
        )
    lightgbm = _optional("lightgbm")
    if lightgbm is None:
        skipped["lightgbm"] = "LightGBM is not installed in the training environment."
    else:
        specs.append(
            ModelSpec(
                "lightgbm",
                "LightGBM",
                lambda **params: lightgbm.LGBMClassifier(
                    random_state=seed, n_jobs=-1, verbosity=-1, **params
                ),
                {"n_estimators": [200], "num_leaves": [15, 31], "learning_rate": [0.03, 0.1]},
            )
        )
    return specs, skipped
