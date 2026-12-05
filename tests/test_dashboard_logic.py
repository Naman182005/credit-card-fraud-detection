import importlib
import sys

import pytest

from tests.streamlit_stub import StreamlitStub, Upload

PAGES = ["overview", "detection", "batch", "performance", "explain", "monitoring", "about"]


def _forget_dashboard_modules():
    for name in list(sys.modules):
        if name.startswith("app.dashboard.views") or name == "app.components.ui":
            del sys.modules[name]
    components = sys.modules.get("app.components")
    if components is not None and hasattr(components, "ui"):
        delattr(components, "ui")


@pytest.fixture
def stub(frame, monkeypatch):
    replacement = StreamlitStub(Upload("batch.csv", frame.head(60).to_csv(index=False).encode()))
    monkeypatch.setitem(sys.modules, "streamlit", replacement)
    _forget_dashboard_modules()
    yield replacement
    _forget_dashboard_modules()


@pytest.mark.parametrize("page", PAGES)
def test_page_logic_runs_against_a_streamlit_stand_in(page, stub, service, transaction, monkeypatch):
    service.predict_one(transaction, explain=False)
    ui = importlib.import_module("app.components.ui")
    monkeypatch.setattr(ui, "get_service", lambda: service)
    importlib.import_module(f"app.dashboard.views.{page}").render()
    assert "title" in stub.names()
    errors = [args for name, args, _ in stub.calls if name == "error" and "Recommended action" not in str(args)]
    assert not errors
