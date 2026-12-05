import numpy as np
import pandas as pd

from src.features.schema import INPUT_FEATURES, PCA_FEATURES, TARGET

FRAUD_SHIFTS = {
    "V3": -3.0, "V4": 2.6, "V10": -3.2, "V11": 2.3,
    "V12": -3.6, "V14": -4.2, "V16": -2.4, "V17": -3.5,
}
TWO_DAYS_IN_SECONDS = 172792


def _sample_times(rng: np.random.Generator, size: int) -> np.ndarray:
    hourly_weight = np.array(
        [2, 1.5, 1, 1, 1, 1.5, 2.5, 4, 6, 7, 8, 8, 8, 8, 8, 8, 8, 7.5, 7, 7, 6.5, 6, 4.5, 3]
    )
    weights = np.tile(hourly_weight, 2)
    hours = rng.choice(48, size=size, p=weights / weights.sum())
    return np.minimum(hours * 3600 + rng.integers(0, 3600, size), TWO_DAYS_IN_SECONDS)


def generate_synthetic_transactions(
    rows: int = 60000,
    fraud_rate: float = 0.006,
    duplicate_rate: float = 0.002,
    seed: int = 42,
) -> pd.DataFrame:
    if rows < 100:
        raise ValueError("At least 100 rows are required.")
    if not 0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5.")
    rng = np.random.default_rng(seed)
    duplicates = int(rows * duplicate_rate)
    unique_rows = rows - duplicates
    fraud_count = max(10, int(round(unique_rows * fraud_rate)))
    labels = np.zeros(unique_rows, dtype=int)
    labels[rng.choice(unique_rows, fraud_count, replace=False)] = 1

    scales = np.linspace(1.9, 0.35, len(PCA_FEATURES))
    components = rng.standard_t(df=8, size=(unique_rows, len(PCA_FEATURES))) * scales

    intensity = np.zeros(unique_rows)
    intensity[labels == 1] = rng.choice(
        [1.0, 0.5, 0.1], size=fraud_count, p=[0.62, 0.24, 0.14]
    )
    unusual_legitimate = (labels == 0) & (rng.random(unique_rows) < 0.004)
    intensity[unusual_legitimate] = rng.uniform(0.4, 0.9, unusual_legitimate.sum())
    intensity *= rng.normal(1.0, 0.25, unique_rows).clip(0.3, 1.7)

    for name, shift in FRAUD_SHIFTS.items():
        column = PCA_FEATURES.index(name)
        components[:, column] += shift * intensity

    amounts = rng.lognormal(mean=3.1, sigma=1.45, size=unique_rows)
    fraud_mask = labels == 1
    amounts[fraud_mask] = np.where(
        rng.random(fraud_count) < 0.45,
        rng.uniform(0.5, 5.0, fraud_count),
        rng.lognormal(mean=4.3, sigma=1.3, size=fraud_count),
    )
    times = _sample_times(rng, unique_rows)
    night_fraud = fraud_mask & (rng.random(unique_rows) < 0.25)
    times[night_fraud] = rng.integers(0, 5 * 3600, night_fraud.sum()) + 86400

    frame = pd.DataFrame(components.round(6), columns=PCA_FEATURES)
    frame["Time"] = times.astype(float)
    frame["Amount"] = amounts.clip(0, 25000).round(2)
    frame[TARGET] = labels
    frame = frame[[*INPUT_FEATURES, TARGET]]
    if duplicates:
        repeated = frame.iloc[rng.choice(unique_rows, duplicates)]
        frame = pd.concat([frame, repeated], ignore_index=True)
    return frame.sort_values("Time", kind="stable").reset_index(drop=True)
