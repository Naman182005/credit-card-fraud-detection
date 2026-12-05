import numpy as np
import pandas as pd

from src.evaluation.metrics import threshold_metrics

STRATEGIES = ("f_beta", "cost", "minimum_recall")


def threshold_table(target, scores, settings: dict) -> pd.DataFrame:
    scores = np.asarray(scores, dtype=float)
    unique = np.unique(scores)
    if len(unique) > 300:
        unique = np.unique(
            np.concatenate([np.quantile(unique, np.linspace(0, 1, 200)), unique[-100:]])
        )
    candidates = (unique[:-1] + unique[1:]) / 2 if len(unique) > 1 else unique
    rows = []
    beta_squared = settings["beta"] ** 2
    for threshold in candidates:
        row = threshold_metrics(target, scores, float(threshold))
        denominator = beta_squared * row["precision"] + row["recall"]
        row["f_beta"] = (
            (1 + beta_squared) * row["precision"] * row["recall"] / denominator if denominator else 0.0
        )
        row["expected_cost"] = (
            row["false_negatives"] * settings["false_negative_cost"]
            + row["false_positives"] * settings["false_positive_cost"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def choose_threshold(target, scores, settings: dict) -> float:
    strategy = settings["strategy"]
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown threshold strategy: {strategy}")
    table = threshold_table(target, scores, settings)
    if strategy == "cost":
        return float(table.loc[table["expected_cost"].idxmin(), "threshold"])
    if strategy == "minimum_recall":
        eligible = table[table["recall"] >= settings["minimum_recall"]]
        if eligible.empty:
            return float(table["threshold"].min())
        return float(eligible.sort_values(["precision", "threshold"], ascending=False).iloc[0]["threshold"])
    return float(table.loc[table["f_beta"].idxmax(), "threshold"])
