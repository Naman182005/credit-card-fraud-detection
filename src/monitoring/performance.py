import pandas as pd

from src.evaluation.metrics import threshold_metrics


def labelled_performance(history: pd.DataFrame) -> dict:
    if history.empty or history["actual_class"].notna().sum() == 0:
        return {"status": "no_labels", "labelled_rows": 0, "metrics": None}
    labelled = history.dropna(subset=["actual_class"])
    metrics = threshold_metrics(labelled["actual_class"], labelled["predicted_class"], 0.5)
    metrics.pop("threshold")
    if labelled["actual_class"].nunique() < 2:
        status = "single_class"
    else:
        status = "available"
    return {"status": status, "labelled_rows": int(len(labelled)), "metrics": metrics}


def daily_volume(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame(columns=["date", "transactions", "flagged", "mean_score"])
    return (
        history.assign(date=history["created_at"].str.slice(0, 10))
        .groupby("date")
        .agg(
            transactions=("id", "count"),
            flagged=("predicted_class", "sum"),
            mean_score=("fraud_probability", "mean"),
        )
        .reset_index()
    )
