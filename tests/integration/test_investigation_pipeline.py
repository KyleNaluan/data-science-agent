"""
Integration tests for Phase B's bounded investigation loop (ADR-0003,
issue D2): hypothesis -> tool -> evidence -> verdict, under a call budget.

All tests use FakeLLMClient — no real API calls.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ds_agent.cli import run_agent
from ds_agent.llm.fake import FakeLLMClient
from ds_agent.report.model import (
    SECTION_KEY_FINDINGS,
    SEVERITY_INFO,
    SEVERITY_WARNING,
)

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SIMPLE_CSV = str(FIXTURES_DIR / "simple.csv")


def _text_and_tool(text: str, tool_id: str, tool_name: str, tool_input: dict | None = None) -> dict:
    return {
        "role": "assistant",
        "content": [
            {"type": "text", "text": text},
            {"type": "tool_use", "id": tool_id, "name": tool_name, "input": tool_input or {}},
        ],
    }


def _text_only(text: str) -> dict:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def _text_and_two_tools(
    text: str,
    first: tuple[str, str, dict],
    second: tuple[str, str, dict],
) -> dict:
    return {
        "role": "assistant",
        "content": [
            {"type": "text", "text": text},
            {"type": "tool_use", "id": first[0], "name": first[1], "input": first[2]},
            {"type": "tool_use", "id": second[0], "name": second[1], "input": second[2]},
        ],
    }


class _RecordingFake(FakeLLMClient):
    """FakeLLMClient that snapshots the message history it is handed on every
    call, so a test can assert the history stays a valid Anthropic transcript
    (no tool_use id left without a matching tool_result)."""

    def __init__(self, responses: list[dict]):
        super().__init__(responses)
        self.seen_messages: list[list[dict]] = []

    def complete(self, system, messages, tools):
        self.seen_messages.append(copy.deepcopy(messages))
        return super().complete(system, messages, tools)


def _assert_no_dangling_tool_use(messages: list[dict]) -> None:
    tool_use_ids: list[str] = []
    tool_result_ids: set[str] = set()
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "tool_use":
                tool_use_ids.append(block["id"])
            elif block.get("type") == "tool_result":
                tool_result_ids.add(block["tool_use_id"])
    dangling = [tid for tid in tool_use_ids if tid not in tool_result_ids]
    assert not dangling, f"tool_use ids with no matching tool_result: {dangling}"


class TestOneInvestigationRecorded:
    """A single hypothesis -> tool -> evidence -> verdict cycle, ending with
    the model's next turn serving double duty as that verdict and the
    executive summary (the design ADR-0003 accepts: a turn's text can close
    a pending investigation and, when it also has no further tool_use,
    become the closing synthesis)."""

    def _llm(self) -> FakeLLMClient:
        return FakeLLMClient(responses=[
            _text_and_tool(
                "age might be right-skewed given the fixture's age spread.",
                "tu_1", "distribution_analysis",
            ),
            _text_only(
                "Confirmed: age is right-skewed. Overall the dataset is clean and ready for review."
            ),
        ])

    def test_investigation_recorded_with_hypothesis_tool_evidence_verdict(self, tmp_path):
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(), interactive=False,
        )
        investigations = state["investigations"]
        assert len(investigations) == 1
        inv = investigations[0]
        assert inv["hypothesis"] == "age might be right-skewed given the fixture's age spread."
        assert inv["tool_name"] == "distribution_analysis"
        assert inv["tool_args"] == {}
        assert inv["executed"] is True
        assert inv["evidence"] is not None
        assert "columns" in inv["evidence"]
        assert inv["verdict"] == (
            "Confirmed: age is right-skewed. Overall the dataset is clean and ready for review."
        )

    def test_executive_summary_populated_from_closing_turn(self, tmp_path):
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(), interactive=False,
        )
        assert state["executive_summary"] == (
            "Confirmed: age is right-skewed. Overall the dataset is clean and ready for review."
        )

    def test_llm_called_exactly_twice(self, tmp_path):
        llm = self._llm()
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=llm, interactive=False)
        assert llm.call_count == 2

    def test_investigation_appears_in_trace_with_verdict(self, tmp_path):
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(), interactive=False)
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entries = [json.loads(line) for line in lines]
        investigation_entries = [e for e in entries if e.get("phase") == "investigation"]
        assert len(investigation_entries) == 1
        assert investigation_entries[0]["tool_name"] == "distribution_analysis"
        assert investigation_entries[0]["verdict"] is not None


class TestBudgetExhaustion:
    """Budget = 2: the third proposed tool call is recorded but not
    executed, and the loop stops there — no exec-summary call spent."""

    def _llm(self) -> FakeLLMClient:
        return FakeLLMClient(responses=[
            _text_and_tool("age might be skewed.", "tu_1", "distribution_analysis"),
            _text_and_tool(
                "Confirmed skewed. Now: age and salary might correlate.",
                "tu_2", "correlation_analysis",
            ),
            _text_and_tool(
                "Weakly correlated. Now: salary might have outliers.",
                "tu_3", "outlier_detection",
            ),
        ])

    def test_budget_caps_executed_investigations(self, tmp_path):
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(),
            interactive=False, investigation_budget=2,
        )
        investigations = state["investigations"]
        assert len(investigations) == 3
        executed = [i for i in investigations if i["executed"]]
        unexecuted = [i for i in investigations if not i["executed"]]
        assert len(executed) == 2
        assert len(unexecuted) == 1

    def test_unexecuted_investigation_has_no_evidence_or_verdict(self, tmp_path):
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(),
            interactive=False, investigation_budget=2,
        )
        unexecuted = [i for i in state["investigations"] if not i["executed"]][0]
        assert unexecuted["tool_name"] == "outlier_detection"
        assert unexecuted["evidence"] is None
        assert unexecuted["verdict"] is None
        assert unexecuted["hypothesis"] == "Weakly correlated. Now: salary might have outliers."

    def test_exhausted_budget_stops_without_extra_llm_call(self, tmp_path):
        """Budget exhaustion is a normal outcome recorded in the report, not
        an error — and it does not spend a further call asking for an
        executive summary once the budget is spent."""
        llm = self._llm()
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=llm,
            interactive=False, investigation_budget=2,
        )
        assert llm.call_count == 3

    def test_run_completes_and_produces_a_full_report(self, tmp_path):
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(),
            interactive=False, investigation_budget=2,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "## Data Quality Scorecard" in content


class TestZeroBudget:
    def test_first_proposed_call_is_immediately_unexecuted(self, tmp_path):
        llm = FakeLLMClient(responses=[
            _text_and_tool("age might be skewed.", "tu_1", "distribution_analysis"),
        ])
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=llm,
            interactive=False, investigation_budget=0,
        )
        assert len(state["investigations"]) == 1
        assert state["investigations"][0]["executed"] is False
        assert llm.call_count == 1


class TestProviderOutage:
    """ADR-0003: a provider outage degrades the report (no investigation
    findings, no executive summary) — it does not fail the run."""

    class _RaisingClient:
        def complete(self, system, messages, tools):
            raise RuntimeError("provider unreachable")

    def test_run_completes_despite_llm_failure(self, tmp_path):
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=self._RaisingClient(), interactive=False,
        )
        assert state["investigations"] == []
        assert state["executive_summary"] is None
        assert (tmp_path / "report.md").exists()

    def test_report_still_has_every_sweep_section(self, tmp_path):
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=self._RaisingClient(), interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        for section in [
            "## Executive Summary",
            "## Data Quality Scorecard",
            "## Distributions",
            "## Categorical Profile",
            "## Temporal Profile",
            "## Correlations",
            "## Group Comparisons",
            "## Feature Engineering Recommendations",
            "## Model Readiness",
        ]:
            assert section in content


class TestNoLLMClient:
    """llm_client=None: the sweep alone still produces a complete report."""

    def test_run_completes_with_no_llm_client(self, tmp_path):
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=None, interactive=False,
        )
        assert state["investigations"] == []
        assert state["executive_summary"] is None
        assert (tmp_path / "report.md").exists()

    def test_zero_llm_calls_recorded_in_trace(self, tmp_path):
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=None, interactive=False)
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entries = [json.loads(line) for line in lines]
        assert all(e.get("phase") != "investigation" for e in entries)


class TestVerdictClassification:
    """The model's explicit verdict marker (CONFIRMED:/REFUTED:/INCONCLUSIVE:)
    is classified into investigation['verdict_status'], and only a confirmed
    hypothesis becomes a WARNING in Key Findings — a refuted or inconclusive
    one stays INFO so it never outranks a real sweep finding."""

    def _run(self, verdict_text: str, tmp_path):
        llm = FakeLLMClient(responses=[
            _text_and_tool(
                "age might be right-skewed given the fixture's age spread.",
                "tu_1", "distribution_analysis",
            ),
            _text_only(verdict_text),
        ])
        return run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=llm, interactive=False,
        )

    def _key_finding_severity(self, state, tool_name: str):
        section = state["report_model"].section(SECTION_KEY_FINDINGS)
        group = section.group("ranked")
        assert group is not None
        for f in group.findings:
            if f.source == f"investigation:{tool_name}":
                return f.severity
        raise AssertionError("investigation finding not present in Key Findings")

    @pytest.mark.parametrize(
        "verdict_text,expected_status,expected_severity",
        [
            ("CONFIRMED: age is clearly right-skewed (skew=1.4).", "confirmed", SEVERITY_WARNING),
            ("REFUTED: age is approximately symmetric (skew=0.05).", "refuted", SEVERITY_INFO),
            ("INCONCLUSIVE: too few rows to judge the skew.", "inconclusive", SEVERITY_INFO),
        ],
    )
    def test_verdict_marker_drives_status_and_severity(
        self, verdict_text, expected_status, expected_severity, tmp_path
    ):
        state = self._run(verdict_text, tmp_path)
        inv = state["investigations"][0]
        assert inv["verdict_status"] == expected_status
        assert self._key_finding_severity(state, "distribution_analysis") == expected_severity

    def test_unmarked_verdict_defaults_to_inconclusive_info(self, tmp_path):
        # No leading marker: a false WARNING is the bug being guarded against,
        # so an unclassifiable verdict is inconclusive (INFO), never confirmed.
        state = self._run("age looks right-skewed to me.", tmp_path)
        inv = state["investigations"][0]
        assert inv["verdict_status"] == "inconclusive"
        assert self._key_finding_severity(state, "distribution_analysis") == SEVERITY_INFO

    def test_verdict_status_recorded_in_trace(self, tmp_path):
        state = self._run("REFUTED: no skew present.", tmp_path)
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entries = [json.loads(line) for line in lines]
        investigation_entries = [e for e in entries if e.get("phase") == "investigation"]
        assert investigation_entries[0]["verdict_status"] == "refuted"


class TestUnknownToolProposed:
    def test_unknown_tool_name_recorded_as_an_error_evidence(self, tmp_path):
        llm = FakeLLMClient(responses=[
            _text_and_tool("Let's check something odd.", "tu_1", "not_a_real_tool"),
            _text_only("Inconclusive — that tool doesn't exist. Dataset otherwise looks fine."),
        ])
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=llm, interactive=False,
        )
        inv = state["investigations"][0]
        assert inv["tool_name"] == "not_a_real_tool"
        assert inv["executed"] is True
        assert "error" in inv["evidence"]


class TestParallelToolUse:
    """The model may return several tool_use blocks in one turn (nothing stops
    it — one-tool-per-turn is only a prompt request). Every block still needs a
    matching tool_result, or the next request carries dangling tool_use ids and
    the real provider rejects it with a 400. Only the first is executed."""

    def _llm(self) -> _RecordingFake:
        return _RecordingFake(responses=[
            _text_and_two_tools(
                "age might be skewed and age/salary might correlate.",
                ("tu_1", "distribution_analysis", {}),
                ("tu_2", "correlation_analysis", {}),
            ),
            _text_only("CONFIRMED: age is right-skewed. Dataset looks clean overall."),
        ])

    def test_only_first_block_is_executed(self, tmp_path):
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(), interactive=False,
        )
        assert len(state["investigations"]) == 1
        inv = state["investigations"][0]
        assert inv["tool_name"] == "distribution_analysis"
        assert inv["executed"] is True
        assert inv["verdict_status"] == "confirmed"

    def test_history_has_no_dangling_tool_use(self, tmp_path):
        llm = self._llm()
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=llm, interactive=False,
        )
        # The second call is the one that would 400 against the real API if the
        # extra parallel block had gone unanswered.
        assert llm.call_count == 2
        _assert_no_dangling_tool_use(llm.seen_messages[-1])

    def test_run_completes_and_produces_a_full_report(self, tmp_path):
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(), interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "## Data Quality Scorecard" in content


class TestBadToolArgumentDegrades:
    """ADR-0003's 'a provider exception degrades the run' extends to the tool
    call itself: a model-chosen argument that raises inside a tool body is
    recorded as error evidence, not allowed to crash the run."""

    def _llm(self) -> FakeLLMClient:
        return FakeLLMClient(responses=[
            _text_and_tool(
                "salary might have z-score outliers.",
                "tu_1", "outlier_detection", {"zscore_threshold": "high"},
            ),
            _text_only("INCONCLUSIVE: the check could not be run. Dataset otherwise looks fine."),
        ])

    def test_tool_error_recorded_as_evidence(self, tmp_path):
        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(), interactive=False,
        )
        inv = state["investigations"][0]
        assert inv["tool_name"] == "outlier_detection"
        assert inv["executed"] is True
        assert "error" in inv["evidence"]

    def test_run_completes_despite_tool_error(self, tmp_path):
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=self._llm(), interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "## Data Quality Scorecard" in content
