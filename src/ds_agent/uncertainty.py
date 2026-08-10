from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

TINY_DATASET_THRESHOLD = 100


@dataclass
class UncertaintyTrigger:
    trigger_type: str
    question: str
    default: Any
    context: dict = field(default_factory=dict)


@dataclass
class FlaggedAssumption:
    trigger_type: str
    question: str
    assumption: Any
    context: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@runtime_checkable
class CheckpointHandler(Protocol):
    """How a run answers an uncertainty trigger.

    The mechanism that raises triggers is generic and keyed by trigger type;
    this is the other half of that — how the answer is obtained is a property
    of the run, not of the trigger. A terminal session asks the user, a
    scripted run applies the documented default, and a web run will persist
    the question and resume when someone answers it.

    Returns `(resolved_value, flagged_assumption_or_None)`. A flagged
    assumption is recorded only when the default was taken without a human
    seeing the question, since that is what the report needs to disclose.
    """

    def resolve(
        self, trigger: UncertaintyTrigger
    ) -> tuple[Any, FlaggedAssumption | None]: ...


class CliHandler:
    """Ask the user, in a terminal, and wait for an answer.

    An empty answer means "your default is fine", which is an answer a person
    gave rather than one taken on their behalf — so nothing is flagged.
    """

    def __init__(
        self,
        ask: Callable[[str], str] | None = None,
        emit: Callable[[str], None] | None = None,
    ) -> None:
        # Resolved at call time rather than bound here, so the builtins stay
        # patchable and a caller can supply its own I/O.
        self._ask = ask
        self._emit = emit

    def resolve(
        self, trigger: UncertaintyTrigger
    ) -> tuple[Any, FlaggedAssumption | None]:
        emit = self._emit or print
        ask = self._ask or input
        emit(f"\n[Uncertainty] {trigger.question}")
        emit(f"  Default: {trigger.default!r}")
        answer = ask("  Your answer (or press Enter to accept default): ").strip()
        return (answer if answer else trigger.default), None


class AutoDefaultHandler:
    """Take the documented default and disclose that it was taken.

    The flagged assumption is the whole point: an unattended run must not
    make a silent judgement call, so every default it applies is surfaced in
    the report for later review.
    """

    def resolve(
        self, trigger: UncertaintyTrigger
    ) -> tuple[Any, FlaggedAssumption | None]:
        return trigger.default, FlaggedAssumption(
            trigger_type=trigger.trigger_type,
            question=trigger.question,
            assumption=trigger.default,
            context=trigger.context,
        )


def is_interactive() -> bool:
    return sys.stdin.isatty()


def default_handler(interactive: bool | None = None) -> CheckpointHandler:
    """The handler a run gets when it does not choose one.

    interactive: None → decide from whether stdin is a terminal.
    """
    if interactive is None:
        interactive = is_interactive()
    return CliHandler() if interactive else AutoDefaultHandler()


def handle_uncertainty(
    trigger: UncertaintyTrigger,
    interactive: bool | None = None,
    handler: CheckpointHandler | None = None,
) -> tuple[Any, FlaggedAssumption | None]:
    """
    Handle an uncertainty trigger.

    Returns (resolved_value, flagged_assumption_or_None).
    Interactive: prompts the user and returns their answer; no FlaggedAssumption recorded.
    Non-interactive: returns the documented default and records a FlaggedAssumption.

    handler overrides both, and is how a caller that is neither a terminal nor
    a script — a web run — answers a trigger.
    """
    return (handler or default_handler(interactive)).resolve(trigger)
