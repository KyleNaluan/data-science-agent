"""Unit tests for the Ollama dev/test-harness client (issue F1).

The real `ollama` package is intentionally not installed for these tests --
that is the point: `OllamaClient` must degrade gracefully (a clear error,
not a crash) when the optional dependency or the endpoint itself is absent.
The "happy path" and "server unreachable" cases are exercised entirely
against a mock swapped in for `ds_agent.llm.ollama._ollama`, per the repo's
convention of never making real network/API calls in tests.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

from ds_agent.llm import ollama as ollama_module
from ds_agent.llm.ollama import (
    OllamaClient,
    _to_anthropic_response,
    _to_ollama_messages,
    _to_ollama_tools,
)


class _FakeResponseError(Exception):
    pass


class _FakeRequestError(Exception):
    pass


def _fake_ollama_module(chat_return=None, chat_side_effect=None):
    """Build a stand-in for the `ollama` package's public surface."""
    fake = types.SimpleNamespace()
    fake.ResponseError = _FakeResponseError
    fake.RequestError = _FakeRequestError

    client_instance = MagicMock()
    if chat_side_effect is not None:
        client_instance.chat.side_effect = chat_side_effect
    else:
        client_instance.chat.return_value = chat_return

    fake.Client = MagicMock(return_value=client_instance)
    return fake, client_instance


class TestOllamaClientAbsentPackage:
    """The package genuinely is not installed in this environment (by design,
    per the hard constraint against installing/requiring Ollama here) -- this
    exercises the real import-failure path, not a simulated one."""

    def test_module_imports_without_the_package_installed(self):
        assert ollama_module._ollama is None

    def test_constructing_client_raises_clear_actionable_error(self):
        with pytest.raises(RuntimeError, match="ollama.*not installed"):
            OllamaClient()


class TestOllamaClientUnreachableEndpoint:
    def test_connection_failure_raises_clear_runtime_error(self, monkeypatch):
        fake_module, client_instance = _fake_ollama_module(
            chat_side_effect=ConnectionRefusedError("connection refused")
        )
        monkeypatch.setattr(ollama_module, "_ollama", fake_module)

        client = OllamaClient(host="http://localhost:11434")
        with pytest.raises(RuntimeError, match="Could not reach Ollama"):
            client.complete(system="sys", messages=[], tools=[])

    def test_response_error_raises_clear_runtime_error(self, monkeypatch):
        fake_module, client_instance = _fake_ollama_module(
            chat_side_effect=_FakeResponseError("model not found")
        )
        monkeypatch.setattr(ollama_module, "_ollama", fake_module)

        client = OllamaClient(host="http://localhost:11434")
        with pytest.raises(RuntimeError, match="Ollama request .* failed"):
            client.complete(system="sys", messages=[], tools=[])

    def test_no_host_configured_falls_back_to_default(self, monkeypatch):
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
        fake_module, client_instance = _fake_ollama_module(
            chat_return={"message": {"role": "assistant", "content": "hi", "tool_calls": []}}
        )
        monkeypatch.setattr(ollama_module, "_ollama", fake_module)

        client = OllamaClient()
        assert client._host == ollama_module.DEFAULT_HOST


class TestOllamaClientHappyPath:
    def test_text_only_response_round_trips(self, monkeypatch):
        fake_module, client_instance = _fake_ollama_module(
            chat_return={"message": {"role": "assistant", "content": "hello there", "tool_calls": []}}
        )
        monkeypatch.setattr(ollama_module, "_ollama", fake_module)

        client = OllamaClient(model="llama3.1", host="http://example:11434")
        result = client.complete(system="be helpful", messages=[{"role": "user", "content": "hi"}], tools=[])

        assert result == {"role": "assistant", "content": [{"type": "text", "text": "hello there"}]}
        fake_module.Client.assert_called_once_with(host="http://example:11434")
        client_instance.chat.assert_called_once()
        _, kwargs = client_instance.chat.call_args
        assert kwargs["model"] == "llama3.1"
        assert kwargs["messages"][0] == {"role": "system", "content": "be helpful"}

    def test_tool_call_response_gets_a_synthetic_id(self, monkeypatch):
        fake_module, client_instance = _fake_ollama_module(
            chat_return={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "correlation", "arguments": {"columns": ["a", "b"]}}}
                    ],
                }
            }
        )
        monkeypatch.setattr(ollama_module, "_ollama", fake_module)

        client = OllamaClient()
        result = client.complete(system="sys", messages=[], tools=[{"name": "correlation", "input_schema": {}}])

        [block] = result["content"]
        assert block["type"] == "tool_use"
        assert block["name"] == "correlation"
        assert block["input"] == {"columns": ["a", "b"]}
        assert block["id"].startswith("toolu_ollama_")


class TestMessageConversion:
    def test_system_and_user_text(self):
        out = _to_ollama_messages("be helpful", [{"role": "user", "content": "hi"}])
        assert out == [
            {"role": "system", "content": "be helpful"},
            {"role": "user", "content": "hi"},
        ]

    def test_assistant_tool_use_then_tool_result_resolves_by_name(self):
        messages = [
            {"role": "user", "content": "check correlation"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "toolu_1", "name": "correlation", "input": {"x": 1}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "r=0.8"},
                ],
            },
        ]
        out = _to_ollama_messages("sys", messages)

        assert out[2] == {
            "role": "assistant",
            "content": "checking",
            "tool_calls": [{"function": {"name": "correlation", "arguments": {"x": 1}}}],
        }
        assert out[3] == {"role": "tool", "content": "r=0.8", "tool_name": "correlation"}

    def test_tools_projected_to_ollama_function_format(self):
        tools = [{"name": "outlier", "description": "detect outliers", "input_schema": {"type": "object"}}]
        out = _to_ollama_tools(tools)
        assert out == [
            {
                "type": "function",
                "function": {
                    "name": "outlier",
                    "description": "detect outliers",
                    "parameters": {"type": "object"},
                },
            }
        ]


class TestResponseConversion:
    def test_dict_shaped_message(self):
        result = _to_anthropic_response({"content": "hi", "tool_calls": []})
        assert result == {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}

    def test_object_shaped_message(self):
        message = types.SimpleNamespace(content="hi", tool_calls=[])
        result = _to_anthropic_response(message)
        assert result == {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}
