import numpy as np
import pytest

from src.data.eda import run_eda
from src.data.loader import Dataset, load_dataset, read_transactions
from src.data.synthetic import generate_synthetic_transactions
from src.features.schema import INPUT_FEATURES, TARGET


def test_synthetic_data_is_reproducible():
    first = generate_synthetic_transactions(rows=1000, seed=3)
    second = generate_synthetic_transactions(rows=1000, seed=3)
    assert first.equals(second)
    assert list(first.columns) == [*INPUT_FEATURES, TARGET]
    assert 0 < first[TARGET].mean() < 0.05


def test_synthetic_generator_rejects_bad_settings():
    with pytest.raises(ValueError):
        generate_synthetic_transactions(rows=10)
    with pytest.raises(ValueError):
        generate_synthetic_transactions(rows=1000, fraud_rate=0.9)


def test_loader_falls_back_to_synthetic(config):
    dataset = load_dataset(config)
    assert dataset.is_synthetic and "SYNTHETIC" in dataset.description
    with pytest.raises(FileNotFoundError):
        load_dataset(config, "real")


def test_loader_reads_csv_without_claiming_it_is_the_reference(frame, tmp_path, config):
    path = tmp_path / "creditcard.csv"
    frame.to_csv(path, index=False)
    settings = {**config, "paths": {**config["paths"], "raw_dataset": str(path)}}
    dataset = load_dataset(settings, "real")
    assert dataset.source == "unverified"
    assert len(dataset.frame) == len(frame)


def test_reading_invalid_files_fails(tmp_path, frame):
    with pytest.raises(FileNotFoundError):
        read_transactions(tmp_path / "missing.csv")
    path = tmp_path / "bad.csv"
    frame.drop(columns="V3").head().to_csv(path, index=False)
    with pytest.raises(ValueError, match="V3"):
        read_transactions(path)


def test_eda_reports_missing_values_and_duplicates(frame, tmp_path):
    damaged = frame.copy()
    damaged.loc[:4, "V1"] = np.nan
    summary = run_eda(Dataset(damaged, "synthetic", tmp_path), tmp_path)
    assert summary["total_missing"] == 5
    assert summary["duplicate_rows"] >= 30
    assert summary["fraud"] + summary["legitimate"] == len(frame)
    assert (tmp_path / "eda" / "correlation_matrix.png").is_file()
    assert "SYNTHETIC" in (tmp_path / "eda_report.md").read_text(encoding="utf-8")
