"""WebHandler: the web layer's `CheckpointHandler` (E4).

Implements `ds_agent.uncertainty.CheckpointHandler` -- the seam A4 already
extracted from `uncertainty.py` (`CliHandler` asks in a terminal,
`AutoDefaultHandler` takes the documented default and discloses it). This
is the third answering mode the seam was built for: persist the question,
pause the run, resume when a human answers through a web form.

`resolve()` runs on the background thread executing the graph (runner.py)
-- it blocks that thread on a `threading.Event` until
`routes.runs.answer_checkpoint` sets it, which is exactly the same shape as
`CliHandler` blocking on `input()`. Nothing here talks HTTP; the route is
what turns an incoming POST into `answer(...)` + `.set()`.
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from ds_agent.uncertainty import FlaggedAssumption, UncertaintyTrigger

from .store import Store


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WebHandler:
    """One instance per run. `checkpoint_ready`/`checkpoint_answers` are
    shared, process-wide dicts (`app.state`) keyed by checkpoint id, since a
    checkpoint id is globally unique (uuid4) and the resume route only ever
    knows the checkpoint id from the URL, not which run's WebHandler
    created it.

    on_pending: called with the checkpoint id the moment it's persisted and
    published (before blocking) -- runner.py wires this to push a
    "checkpoint" event onto the run's SSE queue so a connected browser
    shows the question without needing to poll.
    """

    def __init__(
        self,
        store: Store,
        run_id: str,
        checkpoint_ready: dict[str, threading.Event],
        checkpoint_answers: dict[str, str],
        on_pending: "Callable[[str], None] | None" = None,
    ) -> None:
        self._store = store
        self._run_id = run_id
        self._checkpoint_ready = checkpoint_ready
        self._checkpoint_answers = checkpoint_answers
        self._on_pending = on_pending

    def resolve(self, trigger: UncertaintyTrigger) -> tuple[Any, FlaggedAssumption | None]:
        checkpoint_id = uuid.uuid4().hex
        self._store.create_checkpoint(
            checkpoint_id=checkpoint_id,
            run_id=self._run_id,
            trigger_type=trigger.trigger_type,
            question=trigger.question,
            default_value=trigger.default,
            context=trigger.context,
            created_at=_now(),
        )

        ready = threading.Event()
        self._checkpoint_ready[checkpoint_id] = ready

        if self._on_pending is not None:
            self._on_pending(checkpoint_id)

        ready.wait()

        answer = self._checkpoint_answers.pop(checkpoint_id, None)
        self._checkpoint_ready.pop(checkpoint_id, None)

        # Same rule as CliHandler: a human saw the question (whether they
        # typed an answer or left the field blank to accept the shown
        # default), so nothing here was taken silently -- no
        # FlaggedAssumption, matching resolve()'s documented contract.
        resolved = answer if answer else trigger.default
        return resolved, None
