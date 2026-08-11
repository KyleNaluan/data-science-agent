import copy

import anthropic as _anthropic

_CACHE_CONTROL = {"type": "ephemeral"}


class AnthropicClient:
    """LLM client backed by the real Anthropic Messages API.

    Applies prompt caching (issue F2) to cut per-run token cost on repeated
    calls that share a prefix -- both roles this codebase drives an
    Anthropic client with hit that pattern:

    - Investigation (Phase B, `agent/graph.py`): up to
      `ThresholdConfig.investigation_call_budget` + 1 calls per run, each
      resending the same tool definitions, the same system prompt, and a
      `messages` list that only ever grows (the sweep-results seed message,
      then an appended tool_use/tool_result pair per turn). Every call after
      the first can serve the entire prior prefix from cache and pay full
      price for only the newest turn's tokens.
    - Narration (issue D4, one call per report section): the same tool
      definition and the same static system prompt repeat across every
      section in a run, even though each call's `messages` differs (a
      different section's payload) and so is never cached.

    Two cache_control breakpoints cover both, unconditionally and safely:
      1. The last tool definition, when `tools` is non-empty -- tool
         schemas are invariant within a run for every caller here, so this
         is always a safe bet.
      2. `system`, converted to a cacheable content block, when non-empty --
         static across a caller's whole run in this codebase (see
         `_INVESTIGATION_SYSTEM_PROMPT`'s note on why it holds no per-turn
         interpolation).
    A third breakpoint -- the last block of `messages` -- is added only when
    `len(messages) > 1`, i.e. there is already conversation history to
    extend. A single-message call (narration) never revisits that exact
    message, so marking it would only pay the ~25% cache-write premium for
    zero cache reads; a growing multi-turn call (investigation) does, and
    this is where the majority of the token savings come from.

    See https://platform.claude.com/docs/en/build-with-claude/prompt-caching
    for the cache_control mechanics and the response `usage` fields this
    client passes through unchanged (`cache_creation_input_tokens`,
    `cache_read_input_tokens`) so a caller or test can verify a cache hit.
    """

    def __init__(self, model: str = "claude-sonnet-4-6", **client_kwargs):
        self._client = _anthropic.Anthropic(**client_kwargs)
        self._model = model

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        cached_tools = _with_cached_last_tool(tools)
        cached_system = _with_cached_system(system)
        cached_messages = _with_cached_last_message(messages) if len(messages) > 1 else messages

        response = self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            system=cached_system if cached_system is not None else _anthropic.NOT_GIVEN,
            messages=cached_messages,
            tools=cached_tools or _anthropic.NOT_GIVEN,
        )
        return {
            "role": "assistant",
            "content": [block.model_dump() for block in response.content],
            "usage": response.usage.model_dump(),
        }


def _with_cached_last_tool(tools: list[dict]) -> list[dict]:
    if not tools:
        return tools
    cached = list(tools)
    cached[-1] = {**cached[-1], "cache_control": _CACHE_CONTROL}
    return cached


def _with_cached_system(system: str) -> list[dict] | None:
    if not system:
        return None
    return [{"type": "text", "text": system, "cache_control": _CACHE_CONTROL}]


def _with_cached_last_message(messages: list[dict]) -> list[dict]:
    cached = list(messages)
    last = copy.deepcopy(cached[-1])
    content = last["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    content[-1] = {**content[-1], "cache_control": _CACHE_CONTROL}
    last["content"] = content
    cached[-1] = last
    return cached
