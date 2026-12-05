import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.features.schema import INPUT_FEATURES, PCA_FEATURES

ENGINEERED_FEATURES = [*PCA_FEATURES, "Amount", "LogAmount", "HourSin", "HourCos"]
SECONDS_PER_DAY = 86400


class TransactionFeatureBuilder(BaseEstimator, TransformerMixin):
    def fit(self, features, target=None):
        self.n_features_in_ = len(INPUT_FEATURES)
        return self

    def transform(self, features):
        if isinstance(features, pd.DataFrame):
            frame = features[INPUT_FEATURES]
        else:
            frame = pd.DataFrame(features, columns=INPUT_FEATURES)
        angle = 2 * np.pi * (frame["Time"].to_numpy(dtype=float) % SECONDS_PER_DAY) / SECONDS_PER_DAY
        amount = frame["Amount"].to_numpy(dtype=float)
        return np.column_stack(
            [
                frame[PCA_FEATURES].to_numpy(dtype=float),
                amount,
                np.log1p(np.clip(amount, 0, None)),
                np.sin(angle),
                np.cos(angle),
            ]
        )

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_FEATURES)
