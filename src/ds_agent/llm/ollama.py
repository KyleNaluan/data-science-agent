"""LLM client backed by a local Ollama server.

This is a free dev/test harness only (issue F1) -- it lets the graph be
exercised end-to-end against a real model without spending API credits or
touching a hosted provider. It is never auto-selected: `_build_llm_client`
in `cli.py` only builds one when `--provider ollama` is passed explicitly.
Which model drives production is a separate, still-open decision (see
`docs/adr/`); this client does not preempt it.

The `ollama` package is an optional dependency (`pip install -e ".[ollama]"`)
so that nothing about running the agent normally requires it, or requires an
Ollama server to be installed or reachable on this machine. The import is
deferred so the module always loads; only constructing `OllamaClient`
without the package installed raises a clear, actionable error.
"""

from __future__ import annotations

import json
import os
import uuid

try:
    import ollama as _ollama
except ImportError as _import_error:  # pragma: no cover - exercised via constructor
    _ollama = None
    _IMPORT_ERROR: ImportError | None = _import_error
else:
    _IMPORT_ERROR = None


DEFAULT_MODEL = "llama3.1"
DEFAULT_HOST = "http://localhost:11434"


def _to_ollama_messages(system: str, messages: list[dict]) -> list[dict]:
    """Convert Anthropic-style message history to Ollama's chat format.

    Ollama has no `tool_call_id` concept -- a tool result is matched back to
    its call by `tool_name` alone (see the Ollama tool-calling docs). Since
    every tool_use block this client ever emits carries a synthetic `id`
    (see `_to_anthropic_response`), and that id only ever needs to resolve
    within the same round-trip conversation, a `tool_use_id -> name` map
    built by scanning the assistant turns as we go is enough.
    """
    result: list[dict] = [{"role": "system", "content": system}]
    id_to_name: dict[str, str] = {}

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            if isinstance(content, str):
                result.append({"role": "user", "content": content})
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "tool_result":
                        tool_use_id = block.get("tool_use_id")
                        raw_content = block.get("content")
                        result.append({
                            "role": "tool",
                            "content": (
                                raw_content if isinstance(raw_content, str)
                                else _json_default(raw_content)
                            ),
                            "tool_name": id_to_name.get(tool_use_id, ""),
                        })
                    elif block.get("type") == "text":
                        result.append({"role": "user", "content": block["text"]})

        elif role == "assistant":
            if isinstance(content, str):
                result.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                text = " ".join(
                    b["text"] for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
                tool_use_blocks = [
                    b for b in content
                    if isinstance(b, dict) and b.get("type") == "tool_use"
                ]
                for b in tool_use_blocks:
                    id_to_name[b["id"]] = b["name"]

                assistant_msg: dict = {"role": "assistant", "content": text}
                if tool_use_blocks:
                    assistant_msg["tool_calls"] = [
                        {"function": {"name": b["name"], "arguments": b.get("input") or {}}}
                        for b in tool_use_blocks
                    ]
                result.append(assistant_msg)

    return result


def _json_default(value) -> str:
    return json.dumps(value, default=str)


def _to_ollama_tools(tools: list[dict]) -> list[dict]:
    """Convert Anthropic tool definitions to Ollama's function-calling format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            },
        }
        for t in tools
    ]


def _to_anthropic_response(message) -> dict:
    """Convert an Ollama chat message to an Anthropic-style response dict.

    Ollama tool calls carry no id of their own, so this synthesizes one --
    it only needs to be unique for the round trip within this conversation
    (see `_to_ollama_messages`).
    """
    content: list[dict] = []

    text = message.get("content") if isinstance(message, dict) else message.content
    if text:
        content.append({"type": "text", "text": text})

    tool_calls = (message.get("tool_calls") if isinstance(message, dict) else message.tool_calls) or []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else tc.function
        name = fn.get("name") if isinstance(fn, dict) else fn.name
        arguments = fn.get("arguments") if isinstance(fn, dict) else fn.arguments
        content.append({
            "type": "tool_use",
            "id": f"toolu_ollama_{uuid.uuid4().hex[:24]}",
            "name": name,
            "input": dict(arguments) if arguments else {},
        })

    return {"role": "assistant", "content": content}


class OllamaClient:
    """LLM client for a local Ollama server -- a free dev/test harness only.

    Not the production provider and never auto-selected (see
    `_build_llm_client` in `cli.py`); which model drives production remains
    a separate, pending decision. Requires the optional `ollama` package
    (`pip install -e ".[ollama]"`) and a reachable Ollama endpoint --
    both failures raise a clear `RuntimeError` rather than hanging or
    producing an opaque traceback, so a run degrades gracefully when
    neither is configured.
    """

    DEFAULT_MODEL = DEFAULT_MODEL

    def __init__(self, model: str = DEFAULT_MODEL, host: str | None = None, **client_kwargs):
        if _ollama is None:
            raise RuntimeError(
                "The 'ollama' package is not installed. It is an optional dev/test-harness "
                "dependency -- install it with `pip install -e '.[ollama]'` (or `pip install "
                "ollama`) to use OllamaClient. This never affects the production provider."
            ) from _IMPORT_ERROR

        self._host = host or os.environ.get("OLLAMA_HOST", DEFAULT_HOST)
        self._model = model
        self._client = _ollama.Client(host=self._host, **client_kwargs)

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        ollama_messages = _to_ollama_messages(system, messages)
        ollama_tools = _to_ollama_tools(tools) if tools else None

        try:
            response = self._client.chat(
                model=self._model,
                messages=ollama_messages,
                tools=ollama_tools,
            )
        except (_ollama.ResponseError, _ollama.RequestError) as exc:
            raise RuntimeError(
                f"Ollama request to {self._host} failed (model={self._model!r}): {exc}. "
                "Is the model pulled on that server? OllamaClient is a dev/test harness only."
            ) from exc
        except Exception as exc:
            # Anything else (connection refused, DNS failure, timeout, ...) means the
            # endpoint itself isn't reachable -- surface that plainly rather than an
            # opaque httpx traceback, since this client is expected to degrade
            # gracefully when no local Ollama server is running.
            raise RuntimeError(
                f"Could not reach Ollama at {self._host} (model={self._model!r}): {exc}. "
                "Set OLLAMA_HOST to a reachable endpoint or start a local Ollama server. "
                "OllamaClient is a dev/test harness only, never the production default."
            ) from exc

        message = response["message"] if isinstance(response, dict) else response.message
        return _to_anthropic_response(message)
