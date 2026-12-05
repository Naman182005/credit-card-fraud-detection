import copy

import pytest

from src.config import load_config
from src.data.loader import Dataset
from src.data.synthetic import generate_synthetic_transactions
from src.models.persistence import load_bundle
from src.models.train import train_pipeline


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    return tmp_path_factory.mktemp("workspace")


@pytest.fixture(scope="session")
def config(workspace):
    settings = copy.deepcopy(load_config())
    settings["paths"] = {
        "raw_dataset": str(workspace / "raw" / "creditcard.csv"),
        "synthetic_dataset": str(workspace / "processed" / "synthetic.csv"),
        "sample_directory": str(workspace / "sample"),
        "model_directory": str(workspace / "models"),
        "report_directory": str(workspace / "reports"),
        "database": str(workspace / "database" / "test.db"),
    }
    settings["synthetic"] = {"rows": 4000, "fraud_rate": 0.03, "duplicate_rate": 0.01}
    settings["tuning"] = {"folds": 3, "max_candidates": 2, "max_rows": 4000}
    settings["explainability"] = {"background_rows": 30, "permutations": 20, "top_features": 5}
    settings["monitoring"]["minimum_rows_for_drift"] = 50
    return settings


@pytest.fixture(scope="session")
def frame():
    return generate_synthetic_transactions(rows=4000, fraud_rate=0.03, duplicate_rate=0.01, seed=7)


@pytest.fixture(scope="session")
def trained(config, frame, workspace):
    dataset = Dataset(frame, "synthetic", workspace / "synthetic.csv")
    return train_pipeline(
        dataset,
        config,
        workspace / "models",
        workspace / "reports",
        workspace / "sample",
        only=["logistic_regression", "decision_tree"],
        log=lambda message: None,
    )


@pytest.fixture(scope="session")
def bundle(trained, workspace):
    return load_bundle(workspace / "models" / "final_model.joblib")


@pytest.fixture
def transaction(frame):
    return {name: float(value) for name, value in frame.drop(columns="Class").iloc[0].items()}


@pytest.fixture
def service(bundle, config, tmp_path):
    from database.repository import PredictionRepository
    from src.prediction.service import FraudDetectionService

    return FraudDetectionService(bundle, PredictionRepository(tmp_path / "service.db"), config)
