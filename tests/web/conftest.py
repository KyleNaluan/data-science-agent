"""Shared fixtures for web-layer tests.

Every test gets its own `create_app(data_dir=tmp_path)` -- an isolated
SQLite store and filesystem tree per test, and no live LLM provider: none of
these tests configure an API key, so runs exercise the sweep-only path
(ADR-0003's "the model becomes an enhancement, not a dependency") unless a
test explicitly injects a `FakeLLMClient`.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ds_agent_web.app import create_app
from ds_agent_web.store import Store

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


def trigger_run(client: TestClient, dataset_id: str) -> str:
    """POST /runs and return the new run's id without waiting for it."""
    resp = client.post("/runs", data={"dataset_id": dataset_id}, follow_redirects=False)
    assert resp.status_code == 303, resp.text
    return resp.headers["location"].rsplit("/", 1)[-1]


def wait_for_pending_checkpoint(store: Store, run_id: str, timeout: float = 5.0):
    """Poll the store for a run's background thread to reach a checkpoint.

    The run executes on a real `threading.Thread` alongside the test, so
    this is a genuine (short) race rather than something mockable away;
    fixture CSVs here are small enough that the sweep reaches its first
    checkpoint in well under `timeout`.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        checkpoint = store.get_pending_checkpoint(run_id)
        if checkpoint is not None:
            return checkpoint
        time.sleep(0.02)
    raise AssertionError(f"No checkpoint appeared for run {run_id} within {timeout}s")


def drain_run(client: TestClient, app, run_id: str, timeout: float = 15.0) -> str:
    """Drive a run to completion by polling the store, auto-accepting the
    shown default for any checkpoint it hits along the way (blank answer,
    same as a human leaving the field blank -- CliHandler/WebHandler both
    treat that as "the default is fine", not a silent assumption). Returns
    the run's final status ("done" or "error").

    Deliberately polls rather than reading the SSE stream: TestClient's
    synchronous ASGI transport runs a `client.stream(...)` response to
    completion before your code gets to iterate it, so a checkpoint answer
    posted *while* iterating that same stream never gets a chance to run --
    the run just hangs waiting for an answer nothing will ever send. Every
    real web-triggered run (routes.runs.create_run) now pauses on any
    uncertainty trigger by default (E4), so this is the general-purpose
    "make it finish" helper for tests that exercise something else
    (progress events, report rendering) and don't care what the checkpoint
    behavior is -- `wait_for_pending_checkpoint` + a direct POST is for
    tests about checkpoints specifically.

    A run's SSE queue (app.state.run_queues) is untouched by this -- it
    only ever reads the store -- so a test that also wants the event log
    can call this first, then separately open and drain
    `/runs/{id}/events`: nothing has consumed that queue yet, so the
    reconnect gets the full backlog (every node/checkpoint/done event, in
    order) exactly once.
    """
    store: Store = app.state.store
    answered: set[str] = set()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = store.get_run(run_id)
        if run.status in ("done", "error"):
            return run.status
        checkpoint = store.get_pending_checkpoint(run_id)
        if checkpoint is not None and checkpoint.id not in answered:
            client.post(f"/runs/{run_id}/checkpoints/{checkpoint.id}", data={"answer": ""})
            answered.add(checkpoint.id)
        time.sleep(0.02)
    raise AssertionError(f"Run {run_id} did not reach a terminal state within {timeout}s")


def run_dataset_and_wait(client: TestClient, app, dataset_id: str) -> str:
    """Trigger a run and drive it to completion via `drain_run`.

    Returns the run id. Runs in this test suite have no live LLM provider,
    so this always finishes -- draining to completion (auto-accepting any
    checkpoint's default along the way) is what makes that deterministic
    for a synchronous test rather than polling from the test itself.
    """
    run_id = trigger_run(client, dataset_id)
    drain_run(client, app, run_id)
    return run_id
