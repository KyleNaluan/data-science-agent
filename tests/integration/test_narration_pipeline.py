"""
Integration tests for per-section LLM narrative synthesis (issue D4).

All tests use FakeLLMClient — no real API calls.
"""
from __future__ import annotations

from pathlib import Path

from ds_agent.cli import run_agent
from ds_agent.llm.fake import FakeLLMClient
from tests.helpers import no_investigation_llm

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SIMPLE_CSV = str(FIXTURES_DIR / "simple.csv")


def _narrative_response(text: str) -> dict:
    return {
        "role": "assistant",
        "content": [{
            "type": "tool_use",
            "id": "tu_narr",
            "name": "write_section_narrative",
            "input": {"narrative": text},
        }],
    }


class _StaticNarrator:
    """Returns the same structured narrative for every section it's asked
    about, and counts how many times it was called."""

    def __init__(self, text: str = "This section looks unremarkable overall."):
        self._text = text
        self.call_count = 0

    def complete(self, system, messages, tools):
        self.call_count += 1
        return _narrative_response(self._text)


class TestNarrationDisabledByDefault:
    """No narrator_client -> zero extra LLM calls, deterministic leads only.
    This is what keeps every pre-D4 test (and every existing caller of
    run_agent/build_graph) working unchanged.
    """

    def test_investigator_call_count_unaffected(self, tmp_path):
        llm = no_investigation_llm()
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=llm, interactive=False)
        assert llm.call_count == 1

    def test_report_has_deterministic_leads(self, tmp_path):
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=no_investigation_llm(), interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        dist_section = content.split("## Distributions", 1)[1].split("## Categorical Profile", 1)[0]
        assert "numeric column(s) profiled" in dist_section


class TestNarrationEnabled:
    def test_narrator_text_replaces_deterministic_lead(self, tmp_path):
        narrator = _StaticNarrator("Ages and salaries look ordinary; nothing stands out.")
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=no_investigation_llm(), interactive=False,
            narrator_client=narrator,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "Ages and salaries look ordinary; nothing stands out." in content
        # The deterministic count-based lead is gone, replaced by the narrator's,
        # in every narratable section (the narrator returns the same text for all).
        assert "numeric column(s) profiled" not in content

    def test_narrator_called_once_per_narratable_section_with_content(self, tmp_path):
        narrator = _StaticNarrator()
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=no_investigation_llm(), interactive=False,
            narrator_client=narrator,
        )
        # simple.csv populates all 7 narratable sections with content —
        # Distributions, Categorical Profile, Temporal Profile, Correlations,
        # Group Comparisons, Feature Engineering, Model Readiness.
        assert narrator.call_count == 7

    def test_investigator_and_narrator_are_independent_clients(self, tmp_path):
        """The narrator's calls must not consume the investigator's script."""
        investigator = no_investigation_llm()
        narrator = _StaticNarrator()
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=investigator, interactive=False,
            narrator_client=narrator,
        )
        assert investigator.call_count == 1
        assert narrator.call_count > 0


class TestNarrationFallback:
    def test_provider_outage_falls_back_to_deterministic_lead(self, tmp_path):
        class _RaisingNarrator:
            def complete(self, system, messages, tools):
                raise RuntimeError("narrator unreachable")

        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=no_investigation_llm(), interactive=False,
            narrator_client=_RaisingNarrator(),
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        dist_section = content.split("## Distributions", 1)[1].split("## Categorical Profile", 1)[0]
        assert "numeric column(s) profiled" in dist_section

    def test_narrator_that_ignores_the_tool_falls_back(self, tmp_path):
        """A narrator that answers with plain text instead of calling the
        structured-output tool is treated the same as no answer at all."""
        text_only_narrator = FakeLLMClient(responses=[
            {"role": "assistant", "content": [{"type": "text", "text": "It looks fine I guess."}]},
        ] * 10)
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=no_investigation_llm(), interactive=False,
            narrator_client=text_only_narrator,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "It looks fine I guess." not in content
        dist_section = content.split("## Distributions", 1)[1].split("## Categorical Profile", 1)[0]
        assert "numeric column(s) profiled" in dist_section

    def test_narrator_with_empty_narrative_falls_back(self, tmp_path):
        blank_narrator = FakeLLMClient(responses=[_narrative_response("   ")] * 10)
        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=no_investigation_llm(), interactive=False,
            narrator_client=blank_narrator,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        dist_section = content.split("## Distributions", 1)[1].split("## Categorical Profile", 1)[0]
        assert "numeric column(s) profiled" in dist_section
