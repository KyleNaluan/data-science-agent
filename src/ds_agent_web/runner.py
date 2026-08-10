"""Runs the engine in a background thread and reports its progress.

This is the only module that calls into `ds_agent.agent.graph` -- routes
never build a graph themselves. `compiled.invoke()` (the CLI's call) blocks
until the whole run finishes; a web run needs progress, so this uses
`compiled.stream()` instead (report.md section 3.1, blocker #1) and pushes
one event per completed node onto a thread-safe queue that the SSE route
(`routes.runs`) drains. No graph change was needed for this -- `.stream()`
was already there.

Runs execute on a plain `threading.Thread` rather than an asyncio task
because the graph itself is synchronous, and (from E4 on) a node can block
for an arbitrarily long time inside `WebHandler.resolve()` waiting for a
human to answer a checkpoint -- that has to happen off the event loop or it
would freeze every other request.
"""

from __future__ import annotations

import queue
import threading
from datetime import datetime, timezone
from typing import MutableMapping

from ds_agent.agent.graph import build_graph
from ds_agent.cli import _DEFAULT_TOOLS
from ds_agent.llm.roles import LLMClientMap
from ds_agent.report.model import ReportModel

from .checkpoints import WebHandler
from .store import Store

# The graph's fixed node order (agent/graph.py's build_graph docstring) --
# exposed here so templates can render "what's left" without importing the
# graph module themselves.
NODE_ORDER = ("ingest", "sweep", "investigate", "report_assembly", "deliver")

NODE_LABELS = {
    "ingest": "Ingesting data",
    "sweep": "Running deterministic sweep",
    "investigate": "Investigating findings",
    "report_assembly": "Assembling report",
    "deliver": "Writing report and charts",
}

# Sentinel put on the queue once the run reaches a terminal state -- the SSE
# route's consumer loop stops on it rather than blocking forever.
DONE = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def execute_run(
    store: Store,
    run_id: str,
    csv_path: str,
    output_dir: str,
    events: "queue.Queue[dict | None]",
    llm_client_map: LLMClientMap | None = None,
    report_sink: "MutableMapping[str, ReportModel] | None" = None,
    checkpoint_ready: "MutableMapping[str, threading.Event] | None" = None,
    checkpoint_answers: "MutableMapping[str, str] | None" = None,
) -> None:
    """Run the full graph for one dataset, reporting progress as it goes.

    Intended as a background thread's target. Never raises -- any exception
    from the graph is caught, recorded on the run, and reported as an
    "error" event, matching ADR-0003's "a provider outage degrades the
    report, it does not fail the run" for engine-internal failures, and
    extending the same degrade-not-crash posture to the web run itself.

    report_sink: written to directly (`report_sink[run_id] = report_model`)
    the moment `report_assembly` produces a model, independent of whether
    any SSE client is connected to see the "done" event that also carries
    it (E3) -- report.md's `ReportModel` is the single source the report
    routes render; this is the only place it is captured, since `deliver()`
    writes markdown/charts to disk but never serializes the model itself.

    checkpoint_ready/checkpoint_answers: process-wide, checkpoint-id-keyed
    maps (app.state) this run's `WebHandler` uses to pause on an
    uncertainty trigger and wait for `routes.runs.answer_checkpoint` to
    resolve it (E4). Both None (the default) runs with no checkpoint
    handler at all: `build_graph` then falls back to `AutoDefaultHandler`
    (interactive=False below), applying and disclosing the documented
    default exactly like an unattended CLI run -- the same behavior E2
    shipped before WebHandler existed.
    """
    store.update_run_status(run_id, "running", _now())
    checkpoint_handler = None
    if checkpoint_ready is not None and checkpoint_answers is not None:
        def _on_pending(checkpoint_id: str) -> None:
            store.update_run_status(run_id, "awaiting_checkpoint", _now())
            events.put({"type": "checkpoint", "checkpoint_id": checkpoint_id})

        checkpoint_handler = WebHandler(
            store=store,
            run_id=run_id,
            checkpoint_ready=checkpoint_ready,
            checkpoint_answers=checkpoint_answers,
            on_pending=_on_pending,
        )
    try:
        compiled = build_graph(
            llm_client=llm_client_map,
            tools=_DEFAULT_TOOLS,
            # A web server is never a terminal.
            interactive=False,
            checkpoint_handler=checkpoint_handler,
        )
        initial_state = {
            "csv_path": csv_path,
            "output_dir": output_dir,
            "df": None,
            "tool_results": {},
            "trace_entries": [],
            "report_model": None,
            "report": "",
            "flagged_assumptions": [],
            "extra_csv_paths": [],
            "executive_summary": None,
            "investigations": [],
        }

        report_model = None
        for update in compiled.stream(initial_state):
            for node_name, node_output in update.items():
                events.put({"type": "node", "node": node_name})
                if node_name == "report_assembly" and isinstance(node_output, dict):
                    report_model = node_output.get("report_model")
                    if report_sink is not None and report_model is not None:
                        report_sink[run_id] = report_model

        store.update_run_status(run_id, "done", _now())
        events.put({"type": "done"})
    except Exception as exc:  # noqa: BLE001 -- a run failure is reported, not raised
        store.update_run_status(run_id, "error", _now(), error=str(exc))
        events.put({"type": "error", "message": str(exc)})
    finally:
        events.put(DONE)


def start_run(
    store: Store,
    run_id: str,
    csv_path: str,
    output_dir: str,
    events: "queue.Queue[dict | None]",
    llm_client_map: LLMClientMap | None = None,
    report_sink: "MutableMapping[str, ReportModel] | None" = None,
    checkpoint_ready: "MutableMapping[str, threading.Event] | None" = None,
    checkpoint_answers: "MutableMapping[str, str] | None" = None,
) -> threading.Thread:
    """Spawn `execute_run` on a daemon background thread and return it
    already started -- the route that calls this returns to the client
    immediately (a 303 redirect to the run's progress page) without waiting.
    """
    thread = threading.Thread(
        target=execute_run,
        kwargs=dict(
            store=store,
            run_id=run_id,
            csv_path=csv_path,
            output_dir=output_dir,
            events=events,
            llm_client_map=llm_client_map,
            report_sink=report_sink,
            checkpoint_ready=checkpoint_ready,
            checkpoint_answers=checkpoint_answers,
        ),
        daemon=True,
    )
    thread.start()
    return thread
