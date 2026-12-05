import io
import json

import pandas as pd

from src.config import resolve_path, sample_directory
from src.features.schema import INPUT_FEATURES

MAX_UPLOAD_ROWS = 20000


def read_json(config: dict, key: str, name: str) -> dict | None:
    path = resolve_path(config["paths"][key]) / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_examples(config: dict, data_source: str) -> dict:
    path = sample_directory(config, data_source) / "example_transactions.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["examples"]


def read_upload(content: bytes) -> pd.DataFrame:
    if not content:
        raise ValueError("The uploaded file is empty.")
    try:
        frame = pd.read_csv(io.BytesIO(content), nrows=MAX_UPLOAD_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ValueError("The file could not be read as a CSV.") from error
    if len(frame) > MAX_UPLOAD_ROWS:
        raise ValueError(f"Upload at most {MAX_UPLOAD_ROWS} rows at a time.")
    return frame


def ignored_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in INPUT_FEATURES and column != "Class"]


def batch_download(features: pd.DataFrame, results: pd.DataFrame) -> bytes:
    combined = pd.concat([features[INPUT_FEATURES].reset_index(drop=True), results.reset_index(drop=True)], axis=1)
    return combined.to_csv(index=False).encode("utf-8")


def metrics_table(evaluation: dict, split: str) -> pd.DataFrame:
    names = [
        "precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy", "specificity",
        "balanced_accuracy", "false_positive_rate", "false_negative_rate", "threshold",
    ]
    return pd.DataFrame(
        [{"model": value["title"], **{name: value[split][name] for name in names}} for value in evaluation["models"].values()]
    )


def curve_frame(evaluation: dict, x_key: str, y_key: str) -> pd.DataFrame:
    frames = [
        pd.DataFrame({x_key: value["curves"][x_key], y_key: value["curves"][y_key], "model": value["title"]})
        for value in evaluation["models"].values()
    ]
    return pd.concat(frames, ignore_index=True)


def confusion_frame(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            [metrics["true_negatives"], metrics["false_positives"]],
            [metrics["false_negatives"], metrics["true_positives"]],
        ],
        index=["Actual legitimate", "Actual fraud"],
        columns=["Predicted legitimate", "Predicted fraud"],
    )


def score_histogram(scores: pd.Series, bins: int = 10) -> pd.DataFrame:
    labels = [f"{index / bins:.1f}-{(index + 1) / bins:.1f}" for index in range(bins)]
    grouped = pd.cut(scores, [index / bins for index in range(bins + 1)], labels=labels, include_lowest=True)
    return grouped.value_counts().reindex(labels, fill_value=0).rename("transactions").to_frame()


def ranked(values: dict, top: int = 15) -> pd.DataFrame:
    series = pd.Series(values).sort_values(ascending=False).head(top)
    return series.rename("importance").rename_axis("feature").reset_index()
