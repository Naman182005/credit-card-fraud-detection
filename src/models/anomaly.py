from sklearn.ensemble import IsolationForest

from src.models.wrapper import AnomalyModel
from src.preprocessing.pipeline import build_preprocessor


def train_isolation_forest(features, seed: int, estimators: int = 200) -> AnomalyModel:
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)
    forest = IsolationForest(
        n_estimators=estimators, max_samples=min(2048, len(features)), random_state=seed, n_jobs=-1
    ).fit(transformed)
    return AnomalyModel(preprocessor, forest, -forest.score_samples(transformed))
