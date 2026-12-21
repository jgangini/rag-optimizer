from __future__ import annotations

from tempfile import TemporaryDirectory

import pytest


def pytest_configure(config: pytest.Config) -> None:
    # Importing the API during collection runs recovery before fixtures can isolate it.
    home = TemporaryDirectory(prefix="rag-calibrator-tests-")
    config.add_cleanup(home.cleanup)
    environment = pytest.MonkeyPatch()
    environment.setenv("RAG_CALIBRATOR_HOME", home.name)
    config.add_cleanup(environment.undo)


@pytest.fixture(autouse=True)
def _isolate_real_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CALIBRATOR_SKIP_DOTENV", "1")
