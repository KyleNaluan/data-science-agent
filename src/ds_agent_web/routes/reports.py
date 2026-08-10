"""Sectioned report pages (E3).

Renders the same `ReportModel` the CLI's markdown renderer
(`ds_agent.report.renderer`) consumes -- no markdown re-parsing, no
duplicated section logic. One Jinja partial per section kind mirrors
`renderer.py`'s per-section functions; four sections (Distributions,
Categorical Profile, Temporal Profile, Group Comparisons) share one partial
here just as they share `_render_columns_as_findings` there.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette import status

from ds_agent.report.model import (
    SECTION_CATEGORICAL_PROFILE,
    SECTION_CORRELATIONS,
    SECTION_DISTRIBUTIONS,
    SECTION_EXECUTIVE_SUMMARY,
    SECTION_FEATURE_ENGINEERING,
    SECTION_GROUP_COMPARISONS,
    SECTION_KEY_FINDINGS,
    SECTION_MODEL_READINESS,
    SECTION_SCORECARD,
    SECTION_TEMPORAL_PROFILE,
)

from ..store import Store

router = APIRouter()

_COLUMNS_AS_FINDINGS = "partials/section_columns_as_findings.html"

SECTION_TEMPLATES = {
    SECTION_KEY_FINDINGS: "partials/section_key_findings.html",
    SECTION_EXECUTIVE_SUMMARY: "partials/section_executive_summary.html",
    SECTION_SCORECARD: "partials/section_scorecard.html",
    SECTION_DISTRIBUTIONS: _COLUMNS_AS_FINDINGS,
    SECTION_CATEGORICAL_PROFILE: _COLUMNS_AS_FINDINGS,
    SECTION_TEMPORAL_PROFILE: _COLUMNS_AS_FINDINGS,
    SECTION_GROUP_COMPARISONS: _COLUMNS_AS_FINDINGS,
    SECTION_CORRELATIONS: "partials/section_correlations.html",
    SECTION_FEATURE_ENGINEERING: "partials/section_feature_engineering.html",
    SECTION_MODEL_READINESS: "partials/section_model_readiness.html",
}


def _run_and_dataset(request: Request, run_id: str):
    store: Store = request.app.state.store
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found.")
    dataset = store.get_dataset(run.dataset_id)
    return run, dataset


def _report_model_or_error(request: Request, run):
    if run.status == "error":
        raise HTTPException(status.HTTP_409_CONFLICT, f"Run failed: {run.error}")
    if run.status != "done":
        return None
    model = request.app.state.run_reports.get(run.id)
    if model is None:
        # The run completed but this process never captured its model --
        # either it finished before this process's own run_reports dict
        # existed, or the server restarted (in-memory only, see
        # docs/web-deployment.md). Nothing to render.
        raise HTTPException(
            status.HTTP_410_GONE,
            "This run's report is no longer available in memory. Re-run the analysis.",
        )
    return model


@router.get("/runs/{run_id}/report", response_class=HTMLResponse)
def full_report(request: Request, run_id: str):
    run, dataset = _run_and_dataset(request, run_id)
    model = _report_model_or_error(request, run)
    if model is None:
        return RedirectResponse(url=f"/runs/{run_id}", status_code=status.HTTP_303_SEE_OTHER)

    return request.app.state.templates.TemplateResponse(
        request,
        "report.html",
        {
            "run": run,
            "dataset": dataset,
            "report": model,
            "section_templates": SECTION_TEMPLATES,
        },
    )


@router.get("/runs/{run_id}/report/{section_kind}", response_class=HTMLResponse)
def report_section(request: Request, run_id: str, section_kind: str):
    run, dataset = _run_and_dataset(request, run_id)
    model = _report_model_or_error(request, run)
    if model is None:
        return RedirectResponse(url=f"/runs/{run_id}", status_code=status.HTTP_303_SEE_OTHER)

    section = model.section(section_kind)
    if section is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown report section: {section_kind}")

    return request.app.state.templates.TemplateResponse(
        request,
        "report_section.html",
        {
            "run": run,
            "dataset": dataset,
            "report": model,
            "section": section,
            "section_templates": SECTION_TEMPLATES,
        },
    )
