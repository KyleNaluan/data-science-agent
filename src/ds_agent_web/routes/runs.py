"""Run trigger + progress (E2).

`POST /runs` starts a background run and redirects to its progress page;
`GET /runs/{id}/events` streams that run's progress over SSE. Every fragment
sent down the SSE stream is rendered HTML (`partials/progress_*.html`), not
JSON -- htmx's SSE extension swaps SSE `data:` payloads straight into the
DOM, so the server renders, the browser only swaps (report.md section
3.2's case for HTMX over a client-side framework).
"""

from __future__ import annotations

import asyncio
import queue
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from starlette import status

from ..paths import runs_dir
from ..runner import NODE_LABELS, NODE_ORDER, start_run
from ..store import Store

router = APIRouter()

_TERMINAL_EVENT_TYPES = ("done", "error")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sse_format(event_type: str, html: str) -> str:
    # SSE requires each line of a (possibly multi-line) payload to carry its
    # own "data: " prefix; a blank payload still needs one empty data line
    # or the event is dropped.
    lines = html.splitlines() or [""]
    body = "\n".join(f"data: {line}" for line in lines)
    return f"event: {event_type}\n{body}\n\n"


def _render(request: Request, name: str, **context) -> str:
    templates = request.app.state.templates
    return templates.get_template(name).render(request=request, **context)


def _render_event(request: Request, run_id: str, item: dict) -> tuple[str, str]:
    """(event_type, rendered_html) for one raw runner event."""
    if item["type"] == "node":
        node = item["node"]
        html = _render(
            request, "partials/progress_node.html",
            node=node, label=NODE_LABELS.get(node, node),
        )
        return "node", html
    if item["type"] == "done":
        html = _render(request, "partials/run_done.html", run_id=run_id)
        return "done", html
    if item["type"] == "error":
        html = _render(request, "partials/run_error.html", message=item.get("message", ""))
        return "error", html
    # Forward-compatible default for event types this route doesn't know
    # about yet (e.g. E4's "checkpoint") -- render nothing rather than 500.
    return item["type"], ""


@router.post("/runs")
def create_run(request: Request, dataset_id: str = Form(...)) -> RedirectResponse:
    store: Store = request.app.state.store
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found.")

    run_id = uuid.uuid4().hex
    output_dir = runs_dir(request.app.state.data_dir) / run_id
    store.create_run(run_id, dataset_id, str(output_dir), _now())

    events_q: "queue.Queue[dict | None]" = queue.Queue()
    request.app.state.run_queues[run_id] = events_q

    start_run(
        store=store,
        run_id=run_id,
        csv_path=dataset.stored_path,
        output_dir=str(output_dir),
        events=events_q,
        llm_client_map=request.app.state.llm_client_map,
        report_sink=request.app.state.run_reports,
    )

    return RedirectResponse(url=f"/runs/{run_id}", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/runs/{run_id}", response_class=HTMLResponse)
def run_detail(request: Request, run_id: str) -> HTMLResponse:
    store: Store = request.app.state.store
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found.")
    dataset = store.get_dataset(run.dataset_id)
    return request.app.state.templates.TemplateResponse(
        request,
        "run.html",
        {
            "run": run,
            "dataset": dataset,
            "node_order": NODE_ORDER,
            "node_labels": NODE_LABELS,
        },
    )


@router.get("/runs/{run_id}/events")
async def run_events(request: Request, run_id: str) -> StreamingResponse:
    store: Store = request.app.state.store
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found.")

    events_q = request.app.state.run_queues.get(run_id)

    async def stream():
        if events_q is None:
            # No live queue for this run (already finished before this
            # client connected, or the process restarted) -- report its
            # last known terminal state once from the store and stop.
            if run.status == "error":
                html = _render(request, "partials/run_error.html", message=run.error or "")
                yield _sse_format("error", html)
            else:
                html = _render(request, "partials/run_done.html", run_id=run_id)
                yield _sse_format("done", html)
            return

        while True:
            item = await asyncio.to_thread(events_q.get)
            if item is None:
                break
            event_type, html = _render_event(request, run_id, item)
            yield _sse_format(event_type, html)
            if event_type in _TERMINAL_EVENT_TYPES:
                # Retire this run's queue: a later reconnect (or a second
                # tab) falls back to the store's terminal status above
                # instead of blocking on a queue nobody will ever add to
                # again -- the DONE sentinel this loop hasn't consumed yet
                # would otherwise look, to that reconnect, like a run that
                # produced zero progress events.
                request.app.state.run_queues.pop(run_id, None)
                break

    return StreamingResponse(stream(), media_type="text/event-stream")
