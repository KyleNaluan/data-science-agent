"""
Integration tests for the per-role LLM client map (issue D5): passing an
`LLMClientMap` as `run_agent`'s `llm_client` configures both the
investigator (Phase B, issue D2) and the narrator (per-section prose,
issue D4) from one argument.

All tests use FakeLLMClient — no real API calls.
"""
from __future__ import annotations

from pathlib import Path

from ds_agent.cli import run_agent
from ds_agent.llm.fake import FakeLLMClient
from ds_agent.llm.roles import LLMClientMap
from tests.helpers import no_investigation_llm

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SIMPLE_CSV = str(FIXTURES_DIR / "simple.csv")


def _narrative_response(text: str) -> dict:
    return {
        "role": "assistant",
        "content": [{
            "type": "tool_use", "id": "tu_narr", "name": "write_section_narrative",
            "input": {"narrative": text},
        }],
    }


class TestSharedClientMap:
    """LLMClientMap(investigator=X) with no explicit narrator -- both roles
    resolve to the same client instance (issue D5's default)."""

    def test_single_client_serves_both_roles(self, tmp_path):
        # 1 investigation call + up to 7 narration calls (one per narratable
        # section populated by simple.csv) drawn from the same script.
        shared = FakeLLMClient(responses=(
            [{"role": "assistant", "content": [{"type": "text", "text": "All clear."}]}]
            + [_narrative_response("Narrated from the shared client.")] * 10
        ))
        client_map = LLMClientMap(investigator=shared)

        state = run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=client_map, interactive=False,
        )
        assert state["executive_summary"] == "All clear."
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "Narrated from the shared client." in content
        assert shared.call_count > 1


class TestDistinctRolesInMap:
    def test_investigator_and_narrator_use_their_own_clients(self, tmp_path):
        investigator = no_investigation_llm()
        narrator = FakeLLMClient(responses=[_narrative_response("From the dedicated narrator.")] * 10)
        client_map = LLMClientMap(investigator=investigator, narrator=narrator)

        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=client_map, interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "From the dedicated narrator." in content
        assert investigator.call_count == 1
        assert narrator.call_count > 0


class TestExplicitNarratorClientOverridesTheMap:
    def test_narrator_client_param_wins_over_the_maps_narrator(self, tmp_path):
        map_narrator = FakeLLMClient(responses=[_narrative_response("From the map's narrator.")] * 10)
        override_narrator = FakeLLMClient(responses=[_narrative_response("From the override.")] * 10)
        client_map = LLMClientMap(investigator=no_investigation_llm(), narrator=map_narrator)

        run_agent(
            csv_path=SIMPLE_CSV, output_dir=str(tmp_path),
            llm_client=client_map, interactive=False,
            narrator_client=override_narrator,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "From the override." in content
        assert "From the map's narrator." not in content
        assert map_narrator.call_count == 0


class TestBareClientStillDefaultsToNarrationOff:
    """A bare (non-map) llm_client -- the shape every pre-D5 test and caller
    uses -- keeps narration disabled by default (issue D4's behavior,
    unchanged by D5)."""

    def test_no_narration_calls_without_a_map_or_narrator_client(self, tmp_path):
        llm = no_investigation_llm()
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=llm, interactive=False)
        assert llm.call_count == 1
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "numeric column(s) profiled" in content
