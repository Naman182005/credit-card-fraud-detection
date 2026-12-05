import importlib

import numpy as np
import pandas as pd

from src.features.schema import INPUT_FEATURES

BUILT_IN_METHOD = "Sampled Shapley values (built-in estimator)"
LIBRARY_METHOD = "SHAP permutation explainer"


def sampled_shapley(predict, instance: np.ndarray, background: np.ndarray, permutations: int, seed: int):
    rng = np.random.default_rng(seed)
    width = len(instance)
    pairs = max(1, permutations // 2)
    orders, references = [], []
    for index in range(pairs):
        order = rng.permutation(width)
        reference = background[index % len(background)]
        orders += [order, order[::-1]]
        references += [reference, reference]
    paths = np.empty((len(orders), width + 1, width))
    for row, (order, reference) in enumerate(zip(orders, references)):
        current = reference.copy()
        paths[row, 0] = current
        for step, feature in enumerate(order, start=1):
            current[feature] = instance[feature]
            paths[row, step] = current
    outputs = predict(paths.reshape(-1, width)).reshape(len(orders), width + 1)
    contributions = np.zeros(width)
    for row, order in enumerate(orders):
        contributions[order] += np.diff(outputs[row])
    return contributions / len(orders), float(outputs[:, 0].mean())


def shap_available() -> bool:
    try:
        importlib.import_module("shap")
    except Exception:
        return False
    return True


class FraudExplainer:
    def __init__(self, model, background: pd.DataFrame, permutations: int = 200, seed: int = 42, use_library: bool = True):
        self.model = model
        self.background = background[INPUT_FEATURES].to_numpy(dtype=float)
        self.permutations = permutations
        self.seed = seed
        self.use_library = use_library and shap_available()

    def _predict(self, values: np.ndarray) -> np.ndarray:
        return self.model.predict_score(values)

    def _library_values(self, instance: np.ndarray):
        shap = importlib.import_module("shap")
        explainer = shap.explainers.Permutation(self._predict, self.background, seed=self.seed)
        explanation = explainer(instance.reshape(1, -1), max_evals=max(500, 10 * len(instance)), silent=True)
        return np.asarray(explanation.values)[0], float(np.ravel(explanation.base_values)[0])

    def explain(self, row: pd.Series | dict) -> dict:
        instance = np.array([float(row[name]) for name in INPUT_FEATURES])
        method = BUILT_IN_METHOD
        values = None
        if self.use_library:
            try:
                values, base = self._library_values(instance)
                method = LIBRARY_METHOD
            except Exception:
                values = None
        if values is None:
            values, base = sampled_shapley(
                self._predict, instance, self.background, self.permutations, self.seed
            )
        low = np.quantile(self.background, 0.05, axis=0)
        high = np.quantile(self.background, 0.95, axis=0)
        median = np.median(self.background, axis=0)
        contributions = [
            {
                "feature": name,
                "value": float(instance[index]),
                "typical": float(median[index]),
                "typical_low": float(low[index]),
                "typical_high": float(high[index]),
                "contribution": float(values[index]),
            }
            for index, name in enumerate(INPUT_FEATURES)
        ]
        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        return {
            "method": method,
            "base_value": base,
            "score": float(self._predict(instance.reshape(1, -1))[0]),
            "contributions": contributions,
        }

    def global_importance(self, sample: pd.DataFrame) -> dict:
        totals = np.zeros(len(INPUT_FEATURES))
        for _, row in sample.iterrows():
            for item in self.explain(row)["contributions"]:
                totals[INPUT_FEATURES.index(item["feature"])] += abs(item["contribution"])
        return {name: float(totals[index] / len(sample)) for index, name in enumerate(INPUT_FEATURES)}
