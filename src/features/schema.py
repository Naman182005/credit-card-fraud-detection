import numpy as np
import pandas as pd

PCA_FEATURES = [f"V{index}" for index in range(1, 29)]
INPUT_FEATURES = ["Time", *PCA_FEATURES, "Amount"]
TARGET = "Class"


class FeatureValidationError(ValueError):
    pass


def validate_features(frame: pd.DataFrame, max_reported_rows: int = 5) -> pd.DataFrame:
    if frame.empty:
        raise FeatureValidationError("The input contains no rows.")
    duplicated = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated:
        raise FeatureValidationError(f"Duplicate column names: {duplicated}")
    missing = [column for column in INPUT_FEATURES if column not in frame.columns]
    if missing:
        raise FeatureValidationError(f"Missing required columns: {', '.join(missing)}")
    numeric = frame[INPUT_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    invalid = ~np.isfinite(numeric.to_numpy())
    if invalid.any():
        rows = (np.flatnonzero(invalid.any(axis=1)) + 1)[:max_reported_rows].tolist()
        columns = numeric.columns[invalid.any(axis=0)].tolist()[:max_reported_rows]
        raise FeatureValidationError(
            f"Missing or non-numeric values in data rows {rows}, columns {columns}."
        )
    for column in ("Time", "Amount"):
        if (numeric[column] < 0).any():
            raise FeatureValidationError(f"Column {column} must not contain negative values.")
    return numeric.reset_index(drop=True)
