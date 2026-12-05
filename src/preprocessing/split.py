from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.features.schema import INPUT_FEATURES, TARGET


@dataclass
class DataSplits:
    x_train: pd.DataFrame
    y_train: pd.Series
    x_validation: pd.DataFrame
    y_validation: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series
    duplicates_removed: int

    def describe(self) -> dict:
        return {
            name: {"rows": int(len(target)), "fraud": int(target.sum())}
            for name, target in (
                ("train", self.y_train),
                ("validation", self.y_validation),
                ("test", self.y_test),
            )
        }


def remove_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    cleaned = frame.drop_duplicates().reset_index(drop=True)
    return cleaned, len(frame) - len(cleaned)


def split_dataset(
    frame: pd.DataFrame, validation_size: float, test_size: float, seed: int
) -> DataSplits:
    if validation_size <= 0 or test_size <= 0 or validation_size + test_size >= 1:
        raise ValueError("Validation and test sizes must be positive and sum to less than 1.")
    cleaned, removed = remove_duplicates(frame)
    features, target = cleaned[INPUT_FEATURES], cleaned[TARGET]
    x_rest, x_test, y_rest, y_test = train_test_split(
        features, target, test_size=test_size, stratify=target, random_state=seed
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_rest,
        y_rest,
        test_size=validation_size / (1 - test_size),
        stratify=y_rest,
        random_state=seed,
    )
    return DataSplits(x_train, y_train, x_validation, y_validation, x_test, y_test, removed)
