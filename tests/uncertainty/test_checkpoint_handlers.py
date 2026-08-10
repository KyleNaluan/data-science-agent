"""How a trigger gets answered is now a handler, chosen per run.

`handle_uncertainty`'s contract is unchanged and covered by
`test_uncertainty.py`; these tests are about the seam itself — that the two
shipped handlers behave as the CLI and the non-interactive path always did,
and that a third one can be supplied without touching either.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from ds_agent.uncertainty import (
    AutoDefaultHandler,
    CheckpointHandler,
    CliHandler,
    FlaggedAssumption,
    UncertaintyTrigger,
    default_handler,
    handle_uncertainty,
)


@pytest.fixture
def trigger() -> UncertaintyTrigger:
    return UncertaintyTrigger(
        trigger_type="ambiguous_column_type",
        question="Is 'id' an identifier?",
        default="identifier",
        context={"column": "id"},
    )


class TestCliHandler:
    def test_returns_the_users_answer(self, trigger):
        resolved, assumption = CliHandler(ask=lambda _: "numeric").resolve(trigger)
        assert resolved == "numeric"
        assert assumption is None

    def test_empty_answer_accepts_the_default(self, trigger):
        resolved, _ = CliHandler(ask=lambda _: "").resolve(trigger)
        assert resolved == "identifier"

    def test_an_answered_default_is_not_an_assumption(self, trigger):
        """A person saw the question and said yes; nothing to disclose."""
        _, assumption = CliHandler(ask=lambda _: "").resolve(trigger)
        assert assumption is None

    def test_surrounding_whitespace_is_ignored(self, trigger):
        resolved, _ = CliHandler(ask=lambda _: "  numeric  ").resolve(trigger)
        assert resolved == "numeric"

    def test_shows_the_question_and_the_default(self, trigger):
        written: list[str] = []
        CliHandler(ask=lambda _: "", emit=written.append).resolve(trigger)
        printed = "\n".join(written)
        assert "Is 'id' an identifier?" in printed
        assert "identifier" in printed

    def test_falls_back_to_the_builtins(self, trigger):
        """Resolved at call time, so stdin/stdout stay substitutable."""
        with patch("builtins.input", return_value="numeric") as mock_input:
            resolved, _ = CliHandler().resolve(trigger)
        assert resolved == "numeric"
        assert mock_input.called


class TestAutoDefaultHandler:
    def test_takes_the_documented_default(self, trigger):
        resolved, _ = AutoDefaultHandler().resolve(trigger)
        assert resolved == "identifier"

    def test_discloses_that_it_did(self, trigger):
        _, assumption = AutoDefaultHandler().resolve(trigger)
        assert isinstance(assumption, FlaggedAssumption)
        assert assumption.assumption == "identifier"

    def test_carries_the_trigger_context_through(self, trigger):
        _, assumption = AutoDefaultHandler().resolve(trigger)
        assert assumption.trigger_type == "ambiguous_column_type"
        assert assumption.context == {"column": "id"}


class TestHandlerSelection:
    def test_interactive_runs_ask(self):
        assert isinstance(default_handler(interactive=True), CliHandler)

    def test_unattended_runs_do_not(self):
        assert isinstance(default_handler(interactive=False), AutoDefaultHandler)

    def test_undecided_runs_check_whether_stdin_is_a_terminal(self):
        with patch("ds_agent.uncertainty.is_interactive", return_value=True):
            assert isinstance(default_handler(), CliHandler)
        with patch("ds_agent.uncertainty.is_interactive", return_value=False):
            assert isinstance(default_handler(), AutoDefaultHandler)


class TestCustomHandler:
    def test_a_supplied_handler_answers_instead(self, trigger):
        """The seam the web layer needs: neither a terminal nor a default."""

        class StoredAnswerHandler:
            def __init__(self, answers):
                self.answers = answers
                self.seen = []

            def resolve(self, trigger):
                self.seen.append(trigger.trigger_type)
                return self.answers[trigger.trigger_type], None

        handler = StoredAnswerHandler({"ambiguous_column_type": "categorical"})
        resolved, assumption = handle_uncertainty(trigger, handler=handler)

        assert resolved == "categorical"
        assert assumption is None
        assert handler.seen == ["ambiguous_column_type"]

    def test_a_supplied_handler_wins_over_the_interactive_flag(self, trigger):
        resolved, _ = handle_uncertainty(
            trigger, interactive=False, handler=CliHandler(ask=lambda _: "text")
        )
        assert resolved == "text"

    @pytest.mark.parametrize("handler", [CliHandler(), AutoDefaultHandler()])
    def test_shipped_handlers_satisfy_the_protocol(self, handler):
        assert isinstance(handler, CheckpointHandler)


class TestEveryTriggerTypeStillFlows:
    """The mechanism is generic — a handler must not care which trigger it is."""

    @pytest.mark.parametrize(
        "trigger_type",
        [
            "ambiguous_column_type",
            "tiny_dataset",
            "high_missing_rate",
            "conflicting_schema_hints",
            "ambiguous_join_key",
        ],
    )
    def test_unattended_run_flags_it(self, trigger_type):
        resolved, assumption = handle_uncertainty(
            UncertaintyTrigger(
                trigger_type=trigger_type,
                question="?",
                default="proceed",
                context={},
            ),
            interactive=False,
        )
        assert resolved == "proceed"
        assert assumption.trigger_type == trigger_type
