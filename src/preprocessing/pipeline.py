from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.features.engineering import TransactionFeatureBuilder


def build_preprocessor() -> Pipeline:
    return Pipeline(
        [
            ("features", TransactionFeatureBuilder()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
