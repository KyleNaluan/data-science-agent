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


def read_sse_events(response) -> list[tuple[str, str]]:
    """Parse an SSE byte stream into a list of (event_type, data) pairs."""
    events: list[tuple[str, str]] = []
    event_type = None
    data_lines: list[str] = []
    for raw_line in response.iter_lines():
        line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8")
        if line.startswith("event:"):
            event_type = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].lstrip(" "))
        elif line == "":
            if event_type is not None:
                events.append((event_type, "\n".join(data_lines)))
            event_type, data_lines = None, []
    return events


def run_dataset_and_wait(client: TestClient, dataset_id: str) -> str:
    """Trigger a run and drain its SSE stream to completion (or failure).

    Returns the run id. Runs in this test suite have no live LLM provider,
    so this always finishes -- draining the stream is what makes that
    deterministic for a synchronous test rather than polling.
    """
    resp = client.post("/runs", data={"dataset_id": dataset_id}, follow_redirects=False)
    assert resp.status_code == 303, resp.text
    run_id = resp.headers["location"].rsplit("/", 1)[-1]
    with client.stream("GET", f"/runs/{run_id}/events") as stream:
        read_sse_events(stream)
    return run_id
