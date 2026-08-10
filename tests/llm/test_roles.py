"""Unit tests for per-role LLM client selection (issue D5)."""
from __future__ import annotations

from ds_agent.llm.roles import LLMClientMap


class _StubClient:
    def complete(self, system, messages, tools):
        raise NotImplementedError


class TestLLMClientMapDefaults:
    def test_narrator_defaults_to_investigator(self):
        client = _StubClient()
        m = LLMClientMap(investigator=client)
        assert m.narrator is client

    def test_narrator_can_be_distinct(self):
        cheap, better = _StubClient(), _StubClient()
        m = LLMClientMap(investigator=cheap, narrator=better)
        assert m.investigator is cheap
        assert m.narrator is better
        assert m.investigator is not m.narrator

    def test_investigator_none_leaves_narrator_none_too(self):
        m = LLMClientMap(investigator=None)
        assert m.narrator is None


class TestLLMClientMapOf:
    def test_bare_client_resolves_to_both_roles(self):
        client = _StubClient()
        m = LLMClientMap.of(client)
        assert m.investigator is client
        assert m.narrator is client

    def test_none_resolves_to_an_empty_map(self):
        m = LLMClientMap.of(None)
        assert m.investigator is None
        assert m.narrator is None

    def test_existing_map_passes_through_unchanged(self):
        cheap, better = _StubClient(), _StubClient()
        original = LLMClientMap(investigator=cheap, narrator=better)
        assert LLMClientMap.of(original) is original
