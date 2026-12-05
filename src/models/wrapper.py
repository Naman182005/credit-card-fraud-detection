import numpy as np
import pandas as pd

from src.features.schema import INPUT_FEATURES


def log_odds(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def _as_frame(features) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        return features[INPUT_FEATURES]
    return pd.DataFrame(np.asarray(features, dtype=float), columns=INPUT_FEATURES)


class FraudModel:
    def __init__(self, preprocessor, estimator, calibrator=None):
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.calibrator = calibrator

    def raw_scores(self, features) -> np.ndarray:
        transformed = self.preprocessor.transform(_as_frame(features))
        return self.estimator.predict_proba(transformed)[:, 1]

    def predict_score(self, features) -> np.ndarray:
        scores = self.raw_scores(features)
        if self.calibrator is None:
            return scores
        return self.calibrator.predict_proba(log_odds(scores))[:, 1]


class AnomalyModel:
    def __init__(self, preprocessor, estimator, reference_scores):
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.reference_scores = np.sort(reference_scores)

    def predict_score(self, features) -> np.ndarray:
        transformed = self.preprocessor.transform(_as_frame(features))
        scores = -self.estimator.score_samples(transformed)
        return np.searchsorted(self.reference_scores, scores, side="right") / len(self.reference_scores)
