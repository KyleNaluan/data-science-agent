"""Per-role LLM client selection (issue D5).

Investigation (Phase B's hypothesis -> tool -> evidence -> verdict loop,
issue D2) and narration (per-section prose, issue D4) are different jobs:
investigation is many small bounded tool-calling turns where a cheap model
is plenty; narration is a few short structured-output calls where a better
model is worth it. The `LLMClient` Protocol already supports swapping either
independently -- an injected client is still just an injected client. What
was missing was a way to configure the two roles together instead of a
second bespoke parameter at every call site that wants both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from .base import LLMClient

INVESTIGATOR = "investigator"
NARRATOR = "narrator"


@dataclass(frozen=True)
class LLMClientMap:
    """Resolves which `LLMClient` a given role uses.

    `narrator` defaults to `investigator` when not given explicitly -- the
    sensible default: a single injected client continues to work for both
    roles unchanged, and splitting them (a cheap orchestrator, a better
    narrator) is a one-line override rather than a second parameter every
    caller has to thread through.
    """

    investigator: LLMClient | None
    narrator: LLMClient | None = None

    def __post_init__(self) -> None:
        if self.narrator is None:
            object.__setattr__(self, "narrator", self.investigator)

    @classmethod
    def of(cls, value: "LLMClientMapLike") -> "LLMClientMap":
        """Normalize a bare client, a map, or None into a map.

        This is the seam `build_graph`/`run_agent` use so a caller can keep
        passing a single `LLMClient` (or `None`) exactly as before D5, or
        opt into per-role configuration by passing an `LLMClientMap`
        instead -- both resolve to the same shape from here on.
        """
        if isinstance(value, LLMClientMap):
            return value
        return cls(investigator=value)


LLMClientMapLike = Union[LLMClientMap, LLMClient, None]
