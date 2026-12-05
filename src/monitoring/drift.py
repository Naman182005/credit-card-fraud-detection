import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features.engineering import SECONDS_PER_DAY
from src.features.schema import PCA_FEATURES

DRIFT_FEATURES = ["Amount", "HourOfDay", *PCA_FEATURES]
SCORE_COLUMN = "Score"


def _monitoring_frame(features: pd.DataFrame, scores) -> pd.DataFrame:
    frame = features[["Amount", *PCA_FEATURES]].copy()
    frame["HourOfDay"] = (features["Time"] % SECONDS_PER_DAY) / 3600
    frame[SCORE_COLUMN] = np.asarray(scores, dtype=float)
    return frame[[*DRIFT_FEATURES, SCORE_COLUMN]]


def build_reference(features: pd.DataFrame, scores) -> pd.DataFrame:
    return _monitoring_frame(features, scores).reset_index(drop=True)


def population_stability_index(reference, current, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    count = len(edges) + 1
    expected = np.bincount(np.searchsorted(edges, reference), minlength=count) + 0.5
    observed = np.bincount(np.searchsorted(edges, current), minlength=count) + 0.5
    expected = expected / expected.sum()
    observed = observed / observed.sum()
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def drift_report(reference: pd.DataFrame, features: pd.DataFrame, scores, settings: dict) -> dict:
    rows = len(features)
    minimum = settings["minimum_rows_for_drift"]
    if rows < minimum:
        return {
            "status": "insufficient_data",
            "rows": rows,
            "message": f"At least {minimum} predictions are needed; {rows} available.",
            "features": [],
        }
    current = _monitoring_frame(features, scores)
    results = []
    for name in reference.columns:
        index = population_stability_index(reference[name], current[name])
        test = ks_2samp(reference[name], current[name])
        if index >= settings["psi_alert"]:
            level = "alert"
        elif index >= settings["psi_warning"]:
            level = "warning"
        else:
            level = "stable"
        results.append(
            {
                "feature": name,
                "psi": index,
                "ks_statistic": float(test.statistic),
                "ks_p_value": float(test.pvalue),
                "level": level,
            }
        )
    results.sort(key=lambda item: item["psi"], reverse=True)
    levels = {item["level"] for item in results}
    status = "alert" if "alert" in levels else "warning" if "warning" in levels else "stable"
    return {
        "status": status,
        "rows": rows,
        "message": f"{sum(item['level'] == 'alert' for item in results)} of {len(results)} monitored columns are in alert.",
        "features": results,
    }
