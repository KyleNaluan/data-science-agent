"""E3: sectioned report pages rendering ReportModel, inline charts."""

from __future__ import annotations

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

from .conftest import run_dataset_and_wait, upload_csv

ALL_SECTION_KINDS = (
    SECTION_KEY_FINDINGS,
    SECTION_EXECUTIVE_SUMMARY,
    SECTION_SCORECARD,
    SECTION_DISTRIBUTIONS,
    SECTION_CATEGORICAL_PROFILE,
    SECTION_TEMPORAL_PROFILE,
    SECTION_CORRELATIONS,
    SECTION_GROUP_COMPARISONS,
    SECTION_FEATURE_ENGINEERING,
    SECTION_MODEL_READINESS,
)


class TestFullReportPage:
    def test_renders_all_ten_sections_in_order(self, client, app):
        dataset = upload_csv(client, "simple.csv")
        run_id = run_dataset_and_wait(client, app, dataset["id"])

        resp = client.get(f"/runs/{run_id}/report")
        assert resp.status_code == 200

        # Every section's anchor id appears, and in the fixed CLAUDE.md
        # order (Key Findings first) -- the page is a straight walk of
        # `report.sections`, not a hand-picked subset.
        positions = [resp.text.find(f'id="{kind}"') for kind in ALL_SECTION_KINDS]
        assert all(p != -1 for p in positions), positions
        assert positions == sorted(positions)

    def test_data_quality_scorecard_reflects_the_dataset(self, client, app):
        dataset = upload_csv(client, "simple.csv")
        run_id = run_dataset_and_wait(client, app, dataset["id"])

        resp = client.get(f"/runs/{run_id}/report")
        # simple.csv's columns (id, age, salary, department, hire_date, notes)
        assert "department" in resp.text
        assert "salary" in resp.text

    def test_correlation_chart_is_referenced_inline(self, client, app):
        dataset = upload_csv(client, "simple.csv")
        run_id = run_dataset_and_wait(client, app, dataset["id"])

        resp = client.get(f"/runs/{run_id}/report")
        assert f"/artifacts/{run_id}/charts/" in resp.text

    def test_chart_image_is_actually_servable(self, client, app):
        dataset = upload_csv(client, "simple.csv")
        run_id = run_dataset_and_wait(client, app, dataset["id"])

        report = client.get(f"/runs/{run_id}/report").text
        start = report.find(f"/artifacts/{run_id}/charts/")
        end = report.find('"', start)
        chart_url = report[start:end]

        img_resp = client.get(chart_url)
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"

    def test_unknown_run_is_404(self, client):
        assert client.get("/runs/does-not-exist/report").status_code == 404

    def test_report_for_a_still_running_run_redirects_to_progress(self, client, app):
        # A run that exists in the store but never completed (no queue
        # drained) has no captured ReportModel yet.
        from ds_agent_web.store import Store

        store: Store = app.state.store
        dataset = upload_csv(client, "simple.csv")
        store.create_run("unfinished-run", dataset["id"], "/tmp/nope", "2026-01-01T00:00:00Z")

        resp = client.get("/runs/unfinished-run/report", follow_redirects=False)
        assert resp.status_code == 303
        assert resp.headers["location"] == "/runs/unfinished-run"

    def test_report_for_a_failed_run_is_a_conflict(self, client, app):
        from ds_agent_web.store import Store

        store: Store = app.state.store
        dataset = upload_csv(client, "simple.csv")
        store.create_run("failed-run", dataset["id"], "/tmp/nope", "2026-01-01T00:00:00Z")
        store.update_run_status("failed-run", "error", "2026-01-01T00:00:01Z", error="boom")

        resp = client.get("/runs/failed-run/report")
        assert resp.status_code == 409


class TestSingleSectionPage:
    def test_renders_just_the_requested_section(self, client, app):
        dataset = upload_csv(client, "simple.csv")
        run_id = run_dataset_and_wait(client, app, dataset["id"])

        resp = client.get(f"/runs/{run_id}/report/{SECTION_SCORECARD}")
        assert resp.status_code == 200
        assert f'id="{SECTION_SCORECARD}"' in resp.text
        # Sections other than the requested one aren't rendered on this page.
        assert f'id="{SECTION_MODEL_READINESS}"' not in resp.text

    def test_unknown_section_kind_is_404(self, client, app):
        dataset = upload_csv(client, "simple.csv")
        run_id = run_dataset_and_wait(client, app, dataset["id"])

        resp = client.get(f"/runs/{run_id}/report/not_a_real_section")
        assert resp.status_code == 404

    def test_nav_links_to_every_section(self, client, app):
        dataset = upload_csv(client, "simple.csv")
        run_id = run_dataset_and_wait(client, app, dataset["id"])

        resp = client.get(f"/runs/{run_id}/report/{SECTION_KEY_FINDINGS}")
        for kind in ALL_SECTION_KINDS:
            assert f"/runs/{run_id}/report/{kind}" in resp.text
