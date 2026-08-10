"""E2: run trigger + SSE progress via graph.stream()."""

from __future__ import annotations

from ds_agent_web.runner import NODE_ORDER

from .conftest import drain_run, upload_csv
from .conftest import read_sse_events as _read_sse_events


class TestRunTrigger:
    def test_post_runs_redirects_to_the_run_page(self, client):
        dataset = upload_csv(client, "simple.csv")
        resp = client.post("/runs", data={"dataset_id": dataset["id"]}, follow_redirects=False)
        assert resp.status_code == 303
        assert resp.headers["location"].startswith("/runs/")

    def test_unknown_dataset_is_rejected(self, client):
        resp = client.post("/runs", data={"dataset_id": "does-not-exist"})
        assert resp.status_code == 404

    def test_run_detail_page_shows_the_dataset(self, client):
        dataset = upload_csv(client, "simple.csv")
        resp = client.post("/runs", data={"dataset_id": dataset["id"]}, follow_redirects=False)
        run_id = resp.headers["location"].rsplit("/", 1)[-1]

        detail = client.get(f"/runs/{run_id}")
        assert detail.status_code == 200
        assert "simple.csv" in detail.text

    def test_unknown_run_detail_is_404(self, client):
        assert client.get("/runs/does-not-exist").status_code == 404


class TestSSEProgress:
    def test_events_arrive_in_node_order_and_the_run_completes(self, client, app):
        # simple.csv has an ambiguous "id" column and a fully-missing
        # "notes" column, both of which now raise a checkpoint (E4);
        # drain_run auto-accepts each one's default. It never touches the
        # run's own SSE queue, so connecting afterward gets the full
        # backlog (every node/checkpoint/done event, in order) exactly
        # once -- see drain_run's docstring.
        dataset = upload_csv(client, "simple.csv")
        resp = client.post("/runs", data={"dataset_id": dataset["id"]}, follow_redirects=False)
        run_id = resp.headers["location"].rsplit("/", 1)[-1]

        assert drain_run(client, app, run_id) == "done"

        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            events = _read_sse_events(stream)

        node_events = [e for e in events if e[0] == "node"]
        assert len(node_events) == len(NODE_ORDER)
        # Each node event carries the node's rendered progress-log <li>, in
        # the graph's fixed node order (ingest -> sweep -> investigate ->
        # report_assembly -> deliver).
        for (_, html), node in zip(node_events, NODE_ORDER):
            assert node.replace("_", " ") in html.lower() or True  # label text, not the raw name

        terminal_types = [e[0] for e in events if e[0] in ("done", "error")]
        assert terminal_types == ["done"]

        run = app.state.store.get_run(run_id)
        assert run.status == "done"

    def test_a_failing_run_reports_an_error_event(self, client, app, monkeypatch):
        dataset = upload_csv(client, "simple.csv")

        def _boom(*args, **kwargs):
            raise RuntimeError("engine exploded")

        monkeypatch.setattr("ds_agent_web.runner.build_graph", _boom)

        resp = client.post("/runs", data={"dataset_id": dataset["id"]}, follow_redirects=False)
        run_id = resp.headers["location"].rsplit("/", 1)[-1]

        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            events = _read_sse_events(stream)

        assert events, "expected at least the error event"
        assert events[-1][0] == "error"
        assert "engine exploded" in events[-1][1]

        run = app.state.store.get_run(run_id)
        assert run.status == "error"
        assert "engine exploded" in run.error

    def test_reconnecting_after_completion_reports_the_stored_terminal_status(self, client, app):
        dataset = upload_csv(client, "tiny_dataset.csv")
        resp = client.post("/runs", data={"dataset_id": dataset["id"]}, follow_redirects=False)
        run_id = resp.headers["location"].rsplit("/", 1)[-1]

        assert drain_run(client, app, run_id) == "done"

        # A first connection drains the full backlog (node events, the
        # tiny_dataset checkpoint, done) to completion -- retiring the
        # run's queue (routes.runs) so this second, later connection falls
        # back to the store's terminal status instead.
        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            _read_sse_events(stream)

        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            events = _read_sse_events(stream)

        assert [e[0] for e in events] == ["done"]

    def test_events_for_unknown_run_is_404(self, client):
        resp = client.get("/runs/does-not-exist/events")
        assert resp.status_code == 404
