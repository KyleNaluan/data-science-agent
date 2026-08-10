"""FastAPI application factory for the web layer (Phase 4).

`create_app` wires together the SQLite store, Jinja2 templates, static
assets, and route modules. Nothing here calls into `ds_agent`'s tools or
graph directly -- that happens in `runner.py`, which the route modules call.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ds_agent.llm.base import LLMClient
from ds_agent.llm.roles import LLMClientMap

from .paths import db_path, default_data_dir, datasets_dir, runs_dir
from .routes import datasets as datasets_routes
from .routes import runs as runs_routes
from .store import Store

_PACKAGE_DIR = Path(__file__).resolve().parent
_STATIC_DIR = _PACKAGE_DIR / "static"
_TEMPLATES_DIR = _PACKAGE_DIR / "templates"


def create_app(
    data_dir: Path | str | None = None,
    llm_client_map: LLMClientMap | LLMClient | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    data_dir: where uploaded datasets, run artifacts, and the SQLite store
      live. None uses `paths.default_data_dir()` (a `data/` directory at the
      repo root, or `DS_AGENT_WEB_DATA_DIR` if set) -- tests pass a tmp_path
      to keep runs isolated from each other and from a real deployment.
    llm_client_map: passed straight through to every run's `build_graph`
      call (`runner.execute_run`). None (the default) runs every analysis
      sweep-only, same as the CLI with no provider configured (ADR-0003)
      -- there is no live LLM provider in this environment, and this
      package makes no attempt to auto-detect one the way `cli.py` does for
      the CLI. A real deployment wires a real client or `LLMClientMap` in
      here (see docs/web-deployment.md); tests inject a `FakeLLMClient`.
    """
    resolved_data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    datasets_dir(resolved_data_dir).mkdir(parents=True, exist_ok=True)
    runs_dir(resolved_data_dir).mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="data-science-agent")
    app.state.data_dir = resolved_data_dir
    app.state.store = Store(db_path(resolved_data_dir))
    app.state.templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    app.state.llm_client_map = llm_client_map
    # run_id -> queue.Queue of progress events for that run's SSE stream
    # (routes.runs); populated when a run starts, drained as it streams.
    app.state.run_queues = {}

    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    app.include_router(datasets_routes.router)
    app.include_router(runs_routes.router)

    return app


# uvicorn's factory mode (`uvicorn ds_agent_web.app:create_app --factory`,
# see docs/web-deployment.md) calls this directly, so nothing here runs a
# default app at import time -- tests build their own via `create_app()`
# with an isolated data_dir, and importing this module has no filesystem
# side effects.
