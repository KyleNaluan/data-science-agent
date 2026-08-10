"""Dataset upload and listing (E1).

Uploading only stores the file and a lightweight shape preview (row/column
count via a single `pandas.read_csv`, the same parser the engine itself
uses) -- it never runs any analysis. Analysis starts when a run is
triggered against a stored dataset (`routes.runs`, E2).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette import status
from starlette.concurrency import run_in_threadpool

from ..paths import datasets_dir
from ..store import Dataset, Store

router = APIRouter()

_ALLOWED_SUFFIX = ".csv"
_MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB -- generous for a solo-dev tool


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dataset_to_dict(d: Dataset) -> dict:
    return {
        "id": d.id,
        "filename": d.filename,
        "row_count": d.row_count,
        "column_count": d.column_count,
        "size_bytes": d.size_bytes,
        "uploaded_at": d.uploaded_at,
    }


@router.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    store: Store = request.app.state.store
    datasets = store.list_datasets()
    return request.app.state.templates.TemplateResponse(
        request, "index.html", {"datasets": datasets}
    )


@router.get("/datasets")
def list_datasets(request: Request) -> JSONResponse:
    store: Store = request.app.state.store
    return JSONResponse([_dataset_to_dict(d) for d in store.list_datasets()])


@router.post("/datasets")
async def upload_dataset(request: Request, file: UploadFile) -> RedirectResponse:
    filename = Path(file.filename or "upload.csv").name or "upload.csv"
    if Path(filename).suffix.lower() != _ALLOWED_SUFFIX:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"Only {_ALLOWED_SUFFIX} files are accepted."
        )

    body = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(body) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File too large.")
    if not body:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty.")

    dataset_id = uuid.uuid4().hex
    store: Store = request.app.state.store
    dest_dir = datasets_dir(request.app.state.data_dir) / dataset_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename
    await run_in_threadpool(dest_path.write_bytes, body)

    try:
        df = await run_in_threadpool(pd.read_csv, dest_path)
        row_count, column_count = df.shape
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"Could not parse as CSV: {exc}"
        ) from exc

    store.create_dataset(
        dataset_id=dataset_id,
        filename=filename,
        stored_path=str(dest_path),
        row_count=int(row_count),
        column_count=int(column_count),
        size_bytes=len(body),
        uploaded_at=_now(),
    )

    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
