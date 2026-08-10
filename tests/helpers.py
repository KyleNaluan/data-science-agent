"""Shared FakeLLMClient scripts for integration tests (ADR-0003, Phase 3).

Phase A (the sweep) now runs every default tool automatically in plain
Python -- it makes no LLM calls at all. Most integration tests exist to
check sweep output (routing, uncertainty, section content), not to script a
particular LLM tool-call sequence, so they only need Phase B (investigation)
to end immediately without proposing any follow-up. This is that script,
shared so every pipeline test stops re-deriving it.

Tests that specifically exercise Phase B's hypothesis -> tool -> evidence ->
verdict loop or budget behavior script their own responses instead.
"""
from __future__ import annotations

from ds_agent.llm.fake import FakeLLMClient

NO_INVESTIGATION_TEXT = "Sweep results look complete; no further investigation needed."


def no_investigation_responses() -> list[dict]:
    return [{
        "role": "assistant",
        "content": [{"type": "text", "text": NO_INVESTIGATION_TEXT}],
    }]


def no_investigation_llm() -> FakeLLMClient:
    """A fresh FakeLLMClient that ends Phase B immediately with no tool calls."""
    return FakeLLMClient(responses=no_investigation_responses())
