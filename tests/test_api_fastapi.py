import pytest

pytest.importorskip("fastapi")

from app.api.handlers import ApiState
from tests.api_checks import run_contract, run_errors
from tests.server import running_server

pytestmark = pytest.mark.e2e


@pytest.fixture
def client(config, service):
    from app.api.main import create_app

    with running_server(create_app(ApiState(config, service))) as active:
        yield active


def test_endpoints_over_http(client, transaction):
    run_contract(client, transaction)


def test_error_handling_over_http(client, transaction):
    run_errors(client, transaction)


def test_documentation_is_served(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/predict", "/predict-batch", "/prediction-history", "/health"} <= set(paths)
