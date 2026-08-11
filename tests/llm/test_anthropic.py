"""Unit tests for Anthropic prompt caching (issue F2).

No real API calls -- `anthropic.Anthropic` is mocked throughout, matching
the repo's convention of exercising the LLM client boundary without a live
provider. These assert the request `AnthropicClient.complete()` builds
(cache_control placement) and that cache-related response `usage` fields
(`cache_creation_input_tokens`, `cache_read_input_tokens`) pass through to
the caller unchanged -- the acceptance signal that caching is active.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from ds_agent.llm.anthropic import AnthropicClient


def _fake_response(usage_kwargs=None):
    block = MagicMock()
    block.model_dump.return_value = {"type": "text", "text": "hello"}

    usage = MagicMock()
    usage.model_dump.return_value = {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        **(usage_kwargs or {}),
    }

    response = MagicMock()
    response.content = [block]
    response.usage = usage
    return response


def _client_with_mocked_sdk(monkeypatch, response=None):
    client = AnthropicClient(model="claude-sonnet-4-6", api_key="test-key")
    sdk_client = MagicMock()
    sdk_client.messages.create.return_value = response or _fake_response()
    monkeypatch.setattr(client, "_client", sdk_client)
    return client, sdk_client


class TestUsagePassthrough:
    def test_cache_read_tokens_surface_in_returned_usage(self, monkeypatch):
        client, _ = _client_with_mocked_sdk(
            monkeypatch,
            response=_fake_response({"cache_read_input_tokens": 812, "cache_creation_input_tokens": 0}),
        )
        result = client.complete(system="sys", messages=[{"role": "user", "content": "hi"}], tools=[])
        assert result["usage"]["cache_read_input_tokens"] == 812

    def test_cache_creation_tokens_surface_in_returned_usage(self, monkeypatch):
        client, _ = _client_with_mocked_sdk(
            monkeypatch,
            response=_fake_response({"cache_read_input_tokens": 0, "cache_creation_input_tokens": 2048}),
        )
        result = client.complete(system="sys", messages=[{"role": "user", "content": "hi"}], tools=[])
        assert result["usage"]["cache_creation_input_tokens"] == 2048

    def test_content_still_converts_to_anthropic_style_blocks(self, monkeypatch):
        client, _ = _client_with_mocked_sdk(monkeypatch)
        result = client.complete(system="sys", messages=[{"role": "user", "content": "hi"}], tools=[])
        assert result["role"] == "assistant"
        assert result["content"] == [{"type": "text", "text": "hello"}]


class TestToolCaching:
    def test_last_tool_gets_cache_control(self, monkeypatch):
        client, sdk_client = _client_with_mocked_sdk(monkeypatch)
        tools = [
            {"name": "a", "description": "", "input_schema": {}},
            {"name": "b", "description": "", "input_schema": {}},
        ]
        client.complete(system="sys", messages=[{"role": "user", "content": "hi"}], tools=tools)

        sent_tools = sdk_client.messages.create.call_args.kwargs["tools"]
        assert "cache_control" not in sent_tools[0]
        assert sent_tools[1]["cache_control"] == {"type": "ephemeral"}

    def test_no_tools_means_not_given_sentinel(self, monkeypatch):
        import anthropic as _anthropic

        client, sdk_client = _client_with_mocked_sdk(monkeypatch)
        client.complete(system="sys", messages=[{"role": "user", "content": "hi"}], tools=[])

        assert sdk_client.messages.create.call_args.kwargs["tools"] is _anthropic.NOT_GIVEN

    def test_original_tool_list_not_mutated(self, monkeypatch):
        client, _ = _client_with_mocked_sdk(monkeypatch)
        tools = [{"name": "a", "description": "", "input_schema": {}}]
        client.complete(system="sys", messages=[{"role": "user", "content": "hi"}], tools=tools)
        assert "cache_control" not in tools[0]


class TestSystemCaching:
    def test_system_string_becomes_cached_block(self, monkeypatch):
        client, sdk_client = _client_with_mocked_sdk(monkeypatch)
        client.complete(system="be helpful", messages=[{"role": "user", "content": "hi"}], tools=[])

        sent_system = sdk_client.messages.create.call_args.kwargs["system"]
        assert sent_system == [
            {"type": "text", "text": "be helpful", "cache_control": {"type": "ephemeral"}}
        ]


class TestMessageCaching:
    def test_single_message_call_is_not_cached(self, monkeypatch):
        """A one-shot call (e.g. per-section narration) is never revisited --
        caching it would only pay the write premium for zero reads."""
        client, sdk_client = _client_with_mocked_sdk(monkeypatch)
        client.complete(system="sys", messages=[{"role": "user", "content": "hi"}], tools=[])

        sent_messages = sdk_client.messages.create.call_args.kwargs["messages"]
        assert sent_messages[-1]["content"] == "hi"

    def test_multi_turn_call_caches_the_last_message_block(self, monkeypatch):
        """A growing conversation (e.g. the investigation loop) gets its
        trailing block marked so the prefix before it can be served from
        cache on the next turn."""
        client, sdk_client = _client_with_mocked_sdk(monkeypatch)
        messages = [
            {"role": "user", "content": "seed message"},
            {"role": "assistant", "content": [{"type": "text", "text": "ack"}]},
            {"role": "user", "content": [{"type": "text", "text": "follow up"}]},
        ]
        client.complete(system="sys", messages=messages, tools=[])

        sent_messages = sdk_client.messages.create.call_args.kwargs["messages"]
        last_block = sent_messages[-1]["content"][-1]
        assert last_block["cache_control"] == {"type": "ephemeral"}
        # Earlier turns are untouched.
        assert sent_messages[0]["content"] == "seed message"

    def test_string_content_on_multi_turn_last_message_is_wrapped_and_cached(self, monkeypatch):
        client, sdk_client = _client_with_mocked_sdk(monkeypatch)
        messages = [
            {"role": "user", "content": "seed message"},
            {"role": "assistant", "content": [{"type": "text", "text": "ack"}]},
        ]
        client.complete(system="sys", messages=messages, tools=[])

        sent_messages = sdk_client.messages.create.call_args.kwargs["messages"]
        assert sent_messages[-1]["content"] == [
            {"type": "text", "text": "ack", "cache_control": {"type": "ephemeral"}}
        ]

    def test_original_messages_list_not_mutated(self, monkeypatch):
        client, _ = _client_with_mocked_sdk(monkeypatch)
        messages = [
            {"role": "user", "content": "seed message"},
            {"role": "assistant", "content": [{"type": "text", "text": "ack"}]},
        ]
        client.complete(system="sys", messages=messages, tools=[])
        assert messages[-1]["content"] == [{"type": "text", "text": "ack"}]
