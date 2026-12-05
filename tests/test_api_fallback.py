import pytest

from app.api.fallback import create_fallback_app
from app.api.handlers import ApiState
from tests.api_checks import run_contract, run_errors
from tests.server import running_server

pytestmark = pytest.mark.e2e


@pytest.fixture
def client(config, service):
    with running_server(create_fallback_app(ApiState(config, service))) as active:
        yield active


def test_endpoints_over_http(client, transaction):
    run_contract(client, transaction)


def test_error_handling_over_http(client, transaction):
    run_errors(client, transaction)


def test_api_key_protects_data(client, transaction, monkeypatch):
    monkeypatch.setenv("FRAUD_API_KEY", "local-test-key")
    assert client.post("/predict", json={"transaction": transaction}).status_code == 401
    assert client.get("/prediction-history").status_code == 401
    assert client.get("/health").status_code == 200
    allowed = client.get("/prediction-history", headers={"X-API-Key": "local-test-key"})
    assert allowed.status_code == 200


def test_missing_model_is_reported_without_crashing(config, tmp_path):
    settings = {**config, "paths": {**config["paths"], "model_directory": str(tmp_path)}}
    with running_server(create_fallback_app(ApiState(settings))) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.get("/model-info").status_code == 503
