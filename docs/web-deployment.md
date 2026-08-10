# Web layer deployment notes

Phase 4 (`src/ds_agent_web/`) is a thin FastAPI + HTMX service over the
existing `ds_agent` engine (report.md section 3.3).
This doc covers running it locally and on the secondary PC over the
tailnet, with the repo's real commands.
It is notes, not infrastructure work — nothing here provisions anything.

## Install

```bash
pip install -e ".[web]"
```

`web` is a separate extra from `dev` (`pyproject.toml`) — the CLI-only
install (`pip install -e .`) does not pull in FastAPI/uvicorn/Jinja2.
Running the test suite needs both:

```bash
pip install -e ".[dev,web]"
pytest
```

(the project uses `uv`; `uv sync --extra dev --extra web` is the
equivalent, and is what CI runs — `.github/workflows/ci.yml`.)

## Run it locally

```bash
uvicorn ds_agent_web.app:create_app --factory --host 127.0.0.1 --port 8000
```

`create_app` is a factory, not a module-level `app` instance — importing
`ds_agent_web.app` has no side effects, so uvicorn's `--factory` flag is
required (bare `ds_agent_web.app:app` will not work).
Open `http://127.0.0.1:8000/`, upload a CSV, and trigger a run.

By default:

- Uploaded datasets, run artifacts (`report.md`, `charts/`, `trace.jsonl`),
  and the SQLite store live under a `data/` directory at the repo root
  (`paths.default_data_dir`).
  Override with `DS_AGENT_WEB_DATA_DIR=/some/path`.
- No LLM provider is wired in — every run is sweep-only (ADR-0003: "the
  model becomes an enhancement, not a dependency"), same as the CLI with
  no API key configured.
  See "Wiring a real LLM provider" below to change that.

## Wiring a real LLM provider

`create_app(llm_client_map=...)` accepts the same `LLMClient` /
`LLMClientMap` the CLI's `run_agent` does (`ds_agent.llm.roles`), but
uvicorn's factory mode calls `create_app` with no arguments — there is no
CLI-style `--provider` flag for the web layer.
Wire one in with a small entrypoint module next to your `.env` file (the
same `.env` the CLI reads, via `python-dotenv`):

```python
# asgi.py
from ds_agent.cli import _build_llm_clients
from ds_agent_web.app import create_app

app = create_app(llm_client_map=_build_llm_clients(provider=None, narrator_provider=None))
```

```bash
uvicorn asgi:app --host 127.0.0.1 --port 8000
```

(`provider=None` auto-detects from `GROQ_API_KEY` / `ANTHROPIC_API_KEY` in
the environment, exactly like the CLI; pass explicit provider strings for
a cheap-investigator/better-narrator split, same as `--provider` /
`--narrator-provider`.)
Note this switches back to plain `ds_agent_web.app:app` — a concrete
instance, not `--factory` — since `asgi.py`'s `app` already closes over
the client map.

## Deploying on the secondary PC, over the tailnet

The recommended shape (report.md section 3.3): one `uvicorn` process,
reachable from other tailnet-joined devices, no reverse proxy, no CORS
config, no separate static host — the app already serves its own static
assets (`/static`) and chart images (`/artifacts`).

```bash
uvicorn ds_agent_web.app:create_app --factory --host 0.0.0.0 --port 8000
```

Binding `0.0.0.0` (rather than `127.0.0.1`) is what makes the process
reachable from other machines on the tailnet at the secondary PC's tailnet
IP or MagicDNS name — a private virtual network where every joined device
gets a stable address, reachable from other joined devices and no one
else, with no port-forwarding or public exposure involved.
Whatever tool provides that overlay network for this setup, the app's own
configuration is the same either way: bind `0.0.0.0`, pick a port, done.

**No auth is added, deliberately** (report.md section 3.3, "two things not
to do"). The tailnet membership *is* the access boundary — anyone who can
reach the process is already someone the tailnet trusts. Don't put this
process on a network where that isn't true.

## Known limitations

Worth knowing before relying on this for more than local/tailnet solo use:

- **Single process, in-process state.** `run_queues` (SSE progress),
  `run_reports` (the `ReportModel` the report pages render), and
  `checkpoint_ready`/`checkpoint_answers` (E4) all live in
  `app.state` — a process restart loses in-flight runs and every
  completed run's in-memory report. `GET /runs/{id}/report` on a
  restarted process returns `410 Gone` for a run whose model isn't in
  memory anymore, even though `report.md`/`charts/` are still on disk
  under that run's `output_dir` — the flat markdown file survives, the
  sectioned web view of it currently does not.
- **SQLite, one writer at a time.** `store.Store` serializes every query
  behind a single `threading.Lock` — correct, not built for concurrent
  multi-user write load. Fine at solo-dev scale.
- **A paused checkpoint blocks that run's background thread**, not the
  whole server (other requests, other runs, keep working) — but a run
  left paused indefinitely (no one answers the question) sits there
  indefinitely; there is no timeout.
- **No auth**, by design (above) — do not put this on a network where
  tailnet membership isn't an acceptable trust boundary.

## Development

```bash
pip install -e ".[dev,web]"
pytest tests/web/ -q
```

`tests/web/` uses FastAPI's `TestClient` against `create_app(data_dir=tmp_path)`
— an isolated store and filesystem tree per test, no live LLM provider.
SSE and checkpoint pause/resume are covered end to end without a real
model (`tests/web/test_runs.py`, `tests/web/test_checkpoints.py`).
