import pytest

from app.components import data
from src.config import PROJECT_ROOT


def test_upload_parsing(frame):
    content = frame.head(5).assign(note="x").to_csv(index=False).encode()
    parsed = data.read_upload(content)
    assert len(parsed) == 5 and data.ignored_columns(parsed) == ["note"]
    with pytest.raises(ValueError):
        data.read_upload(b"")


def test_upload_row_limit(monkeypatch, frame):
    monkeypatch.setattr(data, "MAX_UPLOAD_ROWS", 3)
    with pytest.raises(ValueError):
        data.read_upload(frame.head(5).to_csv(index=False).encode())


def test_batch_download_and_chart_tables(service, frame, trained):
    batch = frame.head(10)
    results = service.predict_batch(batch)
    assert data.batch_download(batch, results).decode().count("\n") == 11
    assert len(data.metrics_table(trained, "test")) == 3
    assert set(data.curve_frame(trained, "fpr", "tpr").columns) == {"fpr", "tpr", "model"}
    assert data.score_histogram(results["fraud_probability"])["transactions"].sum() == 10


@pytest.mark.parametrize(
    "page",
    [
        "Overview Dashboard", "Transaction Detection", "Batch Prediction", "Model Performance",
        "Explainable AI", "Monitoring", "About Project",
    ],
)
def test_streamlit_page_runs(page, trained, config, monkeypatch, tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("FRAUD_MODEL_DIR", config["paths"]["model_directory"])
    monkeypatch.setenv("FRAUD_DATABASE", str(tmp_path / "dashboard.db"))
    application = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard" / "streamlit_app.py"), default_timeout=120)
    application.run()
    application.sidebar.radio[0].set_value(page).run()
    assert not application.exception
