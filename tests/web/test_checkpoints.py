"""E4: WebHandler checkpoint UI - pause, question form, resume."""

from __future__ import annotations

from .conftest import (
    read_sse_events,
    trigger_run,
    upload_csv,
    wait_for_pending_checkpoint,
)


class TestCheckpointPause:
    def test_a_tiny_dataset_pauses_the_run_with_a_pending_checkpoint(self, client, app):
        dataset = upload_csv(client, "tiny_dataset.csv")
        run_id = trigger_run(client, dataset["id"])

        checkpoint = wait_for_pending_checkpoint(app.state.store, run_id)

        assert checkpoint.trigger_type == "tiny_dataset"
        assert checkpoint.run_id == run_id
        run = app.state.store.get_run(run_id)
        assert run.status == "awaiting_checkpoint"

    def test_run_detail_page_shows_the_question_even_on_a_fresh_page_load(self, client, app):
        # Not from watching SSE -- store.get_pending_checkpoint, so a
        # reload/reconnect still sees it (routes.runs.run_detail).
        dataset = upload_csv(client, "tiny_dataset.csv")
        run_id = trigger_run(client, dataset["id"])
        wait_for_pending_checkpoint(app.state.store, run_id)

        resp = client.get(f"/runs/{run_id}")
        assert resp.status_code == 200
        assert "Needs your input" in resp.text
        assert "only 10 rows" in resp.text


class TestCheckpointResume:
    def test_answering_resumes_the_run_to_completion(self, client, app):
        dataset = upload_csv(client, "tiny_dataset.csv")
        run_id = trigger_run(client, dataset["id"])
        checkpoint = wait_for_pending_checkpoint(app.state.store, run_id)

        resp = client.post(f"/runs/{run_id}/checkpoints/{checkpoint.id}", data={"answer": ""})
        assert resp.status_code == 200
        assert "resuming" in resp.text.lower()

        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            events = read_sse_events(stream)
        assert events[-1][0] == "done"

        run = app.state.store.get_run(run_id)
        assert run.status == "done"

    def test_accepting_the_default_does_not_flag_an_assumption(self, client, app):
        # Same rule as CliHandler: a human saw the question (even leaving it
        # blank to accept the shown default) so nothing was silently assumed.
        dataset = upload_csv(client, "tiny_dataset.csv")
        run_id = trigger_run(client, dataset["id"])
        checkpoint = wait_for_pending_checkpoint(app.state.store, run_id)
        client.post(f"/runs/{run_id}/checkpoints/{checkpoint.id}", data={"answer": ""})

        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            read_sse_events(stream)

        report = app.state.run_reports[run_id]
        scorecard = report.section("data_quality_scorecard")
        assumptions_group = scorecard.group("flagged_assumptions")
        assert assumptions_group is None or not any(
            f.text.startswith("**tiny_dataset**") for f in assumptions_group.findings
        )

    def test_checkpoint_is_marked_answered_in_the_store(self, client, app):
        dataset = upload_csv(client, "tiny_dataset.csv")
        run_id = trigger_run(client, dataset["id"])
        checkpoint = wait_for_pending_checkpoint(app.state.store, run_id)
        client.post(f"/runs/{run_id}/checkpoints/{checkpoint.id}", data={"answer": "proceed"})

        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            read_sse_events(stream)

        stored = app.state.store.get_checkpoint(checkpoint.id)
        assert stored.status == "answered"
        assert stored.answer == "proceed"

    def test_answering_twice_is_a_conflict(self, client, app):
        dataset = upload_csv(client, "tiny_dataset.csv")
        run_id = trigger_run(client, dataset["id"])
        checkpoint = wait_for_pending_checkpoint(app.state.store, run_id)

        first = client.post(f"/runs/{run_id}/checkpoints/{checkpoint.id}", data={"answer": ""})
        assert first.status_code == 200

        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            read_sse_events(stream)

        second = client.post(f"/runs/{run_id}/checkpoints/{checkpoint.id}", data={"answer": ""})
        assert second.status_code == 409

    def test_unknown_checkpoint_is_404(self, client, app):
        dataset = upload_csv(client, "tiny_dataset.csv")
        run_id = trigger_run(client, dataset["id"])
        wait_for_pending_checkpoint(app.state.store, run_id)

        resp = client.post(f"/runs/{run_id}/checkpoints/does-not-exist", data={"answer": ""})
        assert resp.status_code == 404

        # Clean up the still-blocked background thread so it doesn't leak
        # past the test.
        checkpoint = app.state.store.get_pending_checkpoint(run_id)
        client.post(f"/runs/{run_id}/checkpoints/{checkpoint.id}", data={"answer": ""})
        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            read_sse_events(stream)


class TestSSECheckpointEvent:
    def test_sse_stream_carries_a_checkpoint_event_with_the_question(self, client, app):
        dataset = upload_csv(client, "tiny_dataset.csv")
        run_id = trigger_run(client, dataset["id"])
        checkpoint = wait_for_pending_checkpoint(app.state.store, run_id)

        # Answer immediately so the stream reaches a terminal event and
        # read_sse_events (which reads to stream close) terminates.
        client.post(f"/runs/{run_id}/checkpoints/{checkpoint.id}", data={"answer": ""})

        with client.stream("GET", f"/runs/{run_id}/events") as stream:
            events = read_sse_events(stream)

        checkpoint_events = [e for e in events if e[0] == "checkpoint"]
        assert len(checkpoint_events) == 1
        assert "Needs your input" in checkpoint_events[0][1]
