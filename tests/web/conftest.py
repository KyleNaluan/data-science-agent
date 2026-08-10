"""Shared fixtures for web-layer tests.

Every test gets its own `create_app(data_dir=tmp_path)` -- an isolated
SQLite store and filesystem tree per test, and no live LLM provider: none of
these tests configure an API key, so runs exercise the sweep-only path
(ADR-0003's "the model becomes an enhancement, not a dependency") unless a
test explicitly injects a `FakeLLMClient`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ds_agent_web.app import create_app

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.fixture
def app(tmp_path):
    return create_app(data_dir=tmp_path / "web-data")


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


def upload_csv(client: TestClient, fixture_name: str, filename: str | None = None) -> dict:
    """Upload a fixture CSV and return the dataset the store now has for it."""
    path = FIXTURES_DIR / fixture_name
    with open(path, "rb") as f:
        resp = client.post(
            "/datasets",
            files={"file": (filename or fixture_name, f, "text/csv")},
            follow_redirects=False,
        )
    assert resp.status_code == 303, resp.text
    datasets = client.get("/datasets").json()
    return next(d for d in datasets if d["filename"] == (filename or fixture_name))
