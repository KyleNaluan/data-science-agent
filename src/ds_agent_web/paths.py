"""Where the web layer keeps its own state on disk.

Mirrors `ds_agent.config`'s `_REPO_ROOT` pattern: default to a `data/`
directory at the repo root, overridable by `DS_AGENT_WEB_DATA_DIR` for a
real deployment (see `docs/web-deployment.md`) or by tests that want an
isolated tmp directory.
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def default_data_dir() -> Path:
    override = os.environ.get("DS_AGENT_WEB_DATA_DIR")
    return Path(override) if override else _REPO_ROOT / "data"


def datasets_dir(data_dir: Path) -> Path:
    return data_dir / "datasets"


def runs_dir(data_dir: Path) -> Path:
    return data_dir / "runs"


def db_path(data_dir: Path) -> Path:
    return data_dir / "web.db"
