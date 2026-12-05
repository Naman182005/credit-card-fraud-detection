import numpy as np
import pandas as pd
import pytest

from src.features.engineering import ENGINEERED_FEATURES
from src.features.schema import INPUT_FEATURES, FeatureValidationError, validate_features
from src.preprocessing.pipeline import build_preprocessor
from src.preprocessing.sampling import apply_strategy, smote
from src.preprocessing.split import split_dataset


def test_split_is_stratified_disjoint_and_reproducible(frame):
    first = split_dataset(frame, 0.2, 0.2, 42)
    second = split_dataset(frame, 0.2, 0.2, 42)
    assert first.x_test.index.equals(second.x_test.index)
    assert not set(first.x_train.index) & set(first.x_test.index)
    assert not set(first.x_train.index) & set(first.x_validation.index)
    assert not set(first.x_validation.index) & set(first.x_test.index)
    overall = frame.drop_duplicates()["Class"].mean()
    for target in (first.y_train, first.y_validation, first.y_test):
        assert target.mean() == pytest.approx(overall, abs=0.002)
    assert first.duplicates_removed == len(frame) - len(frame.drop_duplicates())


def test_split_rejects_invalid_sizes(frame):
    with pytest.raises(ValueError):
        split_dataset(frame, 0.6, 0.5, 1)


def test_preprocessor_learns_only_from_training_data(frame):
    train, other = frame.iloc[:2000][INPUT_FEATURES], frame.iloc[2000:][INPUT_FEATURES] * 100
    preprocessor = build_preprocessor().fit(train)
    centre = preprocessor.named_steps["scaler"].center_.copy()
    preprocessor.transform(other)
    assert np.array_equal(centre, preprocessor.named_steps["scaler"].center_)


def test_preprocessor_imputes_missing_values(frame):
    features = frame[INPUT_FEATURES].head(500).copy()
    features.loc[features.index[:20], "V2"] = np.nan
    result = build_preprocessor().fit_transform(features)
    assert result.shape == (500, len(ENGINEERED_FEATURES))
    assert np.isfinite(result).all()


def test_smote_interpolates_minority_only():
    rng = np.random.default_rng(0)
    features = np.vstack([rng.normal(0, 1, (200, 3)), rng.normal(5, 0.2, (10, 3))])
    target = np.array([0] * 200 + [1] * 10)
    resampled, labels = smote(features, target, ratio=0.5)
    assert labels.sum() == 100
    assert np.array_equal(resampled[:210], features)
    generated = resampled[210:]
    minority = features[200:]
    assert (generated >= minority.min(axis=0) - 1e-9).all()
    assert (generated <= minority.max(axis=0) + 1e-9).all()


def test_strategies(frame):
    features, target = frame[INPUT_FEATURES].to_numpy(), frame["Class"].to_numpy()
    assert apply_strategy(features, target, "none", 0.1, 5, 1)[2] is None
    weights = apply_strategy(features, target, "class_weight", 0.1, 5, 1)[2]
    assert weights[target == 1].mean() > weights[target == 0].mean()
    assert len(apply_strategy(features, target, "smote", 0.1, 5, 1)[1]) > len(target)
    with pytest.raises(ValueError):
        apply_strategy(features, target, "other", 0.1, 5, 1)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda data: data.drop(columns="V5"),
        lambda data: data.assign(Amount=-1.0),
        lambda data: data.assign(V1="abc"),
        lambda data: data.assign(V1=np.inf),
        lambda data: data.assign(Time=None),
        lambda data: data.iloc[0:0],
    ],
)
def test_feature_validation_rejects_bad_input(transaction, mutation):
    with pytest.raises(FeatureValidationError):
        validate_features(mutation(pd.DataFrame([transaction])))


def test_feature_validation_orders_columns(transaction):
    shuffled = pd.DataFrame([transaction])[list(reversed(INPUT_FEATURES))]
    assert list(validate_features(shuffled).columns) == INPUT_FEATURES
