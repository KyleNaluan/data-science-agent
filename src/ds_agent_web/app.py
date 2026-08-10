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

from .paths import db_path, default_data_dir, datasets_dir, runs_dir
from .routes import datasets as datasets_routes
from .store import Store

_PACKAGE_DIR = Path(__file__).resolve().parent
_STATIC_DIR = _PACKAGE_DIR / "static"
_TEMPLATES_DIR = _PACKAGE_DIR / "templates"


def create_app(data_dir: Path | str | None = None) -> FastAPI:
    """Build the FastAPI app.

    data_dir: where uploaded datasets, run artifacts, and the SQLite store
      live. None uses `paths.default_data_dir()` (a `data/` directory at the
      repo root, or `DS_AGENT_WEB_DATA_DIR` if set) -- tests pass a tmp_path
      to keep runs isolated from each other and from a real deployment.
    """
    resolved_data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    datasets_dir(resolved_data_dir).mkdir(parents=True, exist_ok=True)
    runs_dir(resolved_data_dir).mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="data-science-agent")
    app.state.data_dir = resolved_data_dir
    app.state.store = Store(db_path(resolved_data_dir))
    app.state.templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    app.include_router(datasets_routes.router)

    return app


# uvicorn's factory mode (`uvicorn ds_agent_web.app:create_app --factory`,
# see docs/web-deployment.md) calls this directly, so nothing here runs a
# default app at import time -- tests build their own via `create_app()`
# with an isolated data_dir, and importing this module has no filesystem
# side effects.
