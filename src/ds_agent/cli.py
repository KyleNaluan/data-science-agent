from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

import typer

from .agent.graph import build_graph
from .config import load_thresholds
from .llm.base import LLMClient
from .llm.roles import LLMClientMap
from .uncertainty import CheckpointHandler
from .tools.categorical_profile import CategoricalProfileTool
from .tools.correlation import CorrelationTool
from .tools.distribution import DistributionTool
from .tools.feature_suggestion import FeatureSuggestionTool
from .tools.group_comparison import GroupComparisonTool
from .tools.missing_value import MissingValueTool
from .tools.model_readiness import ModelReadinessTool
from .tools.outlier import OutlierTool
from .tools.schema_file_parser import parse_schema_file
from .tools.schema_inference import SchemaInferenceTool
from .tools.temporal_profile import TemporalProfileTool

app = typer.Typer(help="Data science agent -- EDA + report generation.")

_DEFAULT_TOOLS = [
    SchemaInferenceTool(),
    MissingValueTool(),
    DistributionTool(),
    OutlierTool(),
    CorrelationTool(),
    CategoricalProfileTool(),
    TemporalProfileTool(),
    GroupComparisonTool(),
    FeatureSuggestionTool(),
    ModelReadinessTool(),
]


def _build_llm_client(provider: str | None) -> LLMClient:
    """Instantiate the correct LLM client.

    If provider is None, auto-select based on which API key is present in the
    environment (.env is already loaded by this point):
      GROQ_API_KEY present  -> GroqClient
      ANTHROPIC_API_KEY present -> AnthropicClient
    Raises a clear error if neither key is set.

    'ollama' is never auto-selected -- it is a free dev/test harness against
    a local Ollama server (issue F1), not a production provider, so it only
    activates when passed explicitly via --provider/--narrator-provider.
    Which model drives production is a separate, still-open decision.
    """
    resolved = provider or (
        "groq" if os.environ.get("GROQ_API_KEY") else
        "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else
        None
    )

    if resolved == "groq":
        from .llm.groq import GroqClient
        return GroqClient()
    elif resolved == "anthropic":
        from .llm.anthropic import AnthropicClient
        return AnthropicClient()
    elif resolved == "ollama":
        from .llm.ollama import OllamaClient
        return OllamaClient()
    else:
        raise RuntimeError(
            "No LLM provider configured. Set GROQ_API_KEY or ANTHROPIC_API_KEY in your .env file, "
            "or pass --provider explicitly (use --provider ollama for the local dev/test harness)."
        )


def _build_llm_clients(provider: str | None, narrator_provider: str | None) -> LLMClientMap:
    """Build the per-role client map (issue D5).

    `provider` selects the investigator (Phase B's hypothesis loop, issue
    D2). `narrator_provider` selects the narrator (per-section prose, issue
    D4); omitted, it reuses the investigator's own client instance -- the
    sensible default (a cheap orchestrator can also be the narrator when
    nothing better is configured). A distinct value builds a second client,
    e.g. a cheap model for investigation and a stronger one for narrative
    synthesis (the split the spec recommends).
    """
    investigator = _build_llm_client(provider)
    narrator = investigator if narrator_provider is None else _build_llm_client(narrator_provider)
    return LLMClientMap(investigator=investigator, narrator=narrator)


def run_agent(
    csv_path: str,
    output_dir: str,
    llm_client: LLMClient | LLMClientMap | None,
    interactive: bool | None = None,
    missing_threshold: float | None = None,
    investigation_budget: int | None = None,
    schema_hints: dict[str, str] | None = None,
    extra_csv_paths: list[str] | None = None,
    narrator_client: LLMClient | None = None,
    checkpoint_handler: CheckpointHandler | None = None,
) -> dict:
    """
    Run the agent pipeline end-to-end and return the final graph state.

    The state carries the `ReportModel` alongside the rendered markdown, so a
    caller that wants the report in another form reads it from here rather
    than re-parsing report.md.

    Accepts an injected LLM client so callers (tests, CLI, future service wrappers)
    can substitute any conforming implementation without touching the graph.
    llm_client may be None: the sweep (Phase A) still runs and produces a
    complete report, just with no investigation findings and no executive
    summary (ADR-0003). llm_client may also be an `LLMClientMap` (issue D5)
    to configure both roles from a single argument.

    interactive controls uncertainty checkpoints:
      None  → auto-detect via sys.stdin.isatty()
      True  → always prompt the user
      False → always apply defaults and record FlaggedAssumptions

    missing_threshold overrides the missing-value-rate threshold from config/defaults.
    investigation_budget overrides Phase B's follow-up tool-call ceiling (issue D2).
    schema_hints: pre-parsed column→type mapping from a schema file (issue #7).
    extra_csv_paths: additional CSV paths to join with primary (issue #8).
    narrator_client: LLMClient used for per-section narrative synthesis
      (issue D4). None (the default) disables narration -- every section
      keeps its deterministic lead and no extra LLM calls are made.
    checkpoint_handler: how uncertainty triggers are answered (issue E4).
      None (the default, what the CLI below always passes) keeps today's
      behaviour: `default_handler(interactive)` -- prompt at a terminal,
      auto-default otherwise. A caller outside the CLI (ds_agent_web) can
      pass a `WebHandler` to pause the run for a web form's answer instead.
    """
    thresholds = load_thresholds(
        **{
            k: v for k, v in {
                "missing_value_rate": missing_threshold,
                "investigation_call_budget": investigation_budget,
            }.items()
            if v is not None
        }
    )
    compiled = build_graph(
        llm_client=llm_client,
        tools=_DEFAULT_TOOLS,
        interactive=interactive,
        thresholds=thresholds,
        schema_hints=schema_hints,
        narrator_client=narrator_client,
        checkpoint_handler=checkpoint_handler,
    )
    initial_state = {
        "csv_path": csv_path,
        "output_dir": output_dir,
        "df": None,
        "tool_results": {},
        "trace_entries": [],
        "report_model": None,
        "report": "",
        "flagged_assumptions": [],
        "extra_csv_paths": extra_csv_paths or [],
        "executive_summary": None,
        "investigations": [],
    }
    return compiled.invoke(initial_state)


@app.command()
def analyze(
    csv_path: Path = typer.Argument(..., help="Path to the primary CSV file to analyze."),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir", "-o",
        help="Directory to write report and trace. Defaults to a timestamped subdirectory next to the CSV.",
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider", "-p",
        help=(
            "LLM provider: 'anthropic', 'groq', or 'ollama' (local dev/test harness only, "
            "requires a reachable Ollama server -- never auto-selected). Auto-detected "
            "between 'anthropic' and 'groq' from .env if omitted."
        ),
    ),
    narrator_provider: Optional[str] = typer.Option(
        None,
        "--narrator-provider",
        help=(
            "LLM provider for per-section narrative synthesis (issue D4). "
            "Defaults to the same provider as --provider -- pass a different "
            "one for a cheap investigator / better narrator split."
        ),
    ),
    missing_threshold: Optional[float] = typer.Option(
        None,
        "--missing-threshold",
        help=(
            "Missing-value rate threshold (0.0–1.0) above which an uncertainty checkpoint fires. "
            "Overrides the value in ds_agent.toml for this run only. Default: 0.20."
        ),
    ),
    investigation_budget: Optional[int] = typer.Option(
        None,
        "--investigation-budget",
        help=(
            "Phase B's follow-up tool-call ceiling (issue D2). "
            "Overrides the value in ds_agent.toml for this run only. Default: 5."
        ),
    ),
    schema_file: Optional[Path] = typer.Option(
        None,
        "--schema-file",
        help=(
            "Optional JSON schema file specifying expected column types. "
            "Format: {\"columns\": {\"col_name\": \"type\", ...}}. "
            "Conflicts with inferred types trigger an uncertainty checkpoint."
        ),
    ),
    extra_csv: Optional[List[Path]] = typer.Option(
        None,
        "--extra-csv",
        help=(
            "Additional CSV file(s) to join with the primary CSV. "
            "Can be specified multiple times. Join keys are inferred automatically."
        ),
    ),
) -> None:
    if not csv_path.exists():
        typer.echo(f"Error: file not found: {csv_path}", err=True)
        raise typer.Exit(1)

    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = csv_path.parent / f"ds_agent_run_{stamp}"

    schema_hints: dict[str, str] | None = None
    if schema_file is not None:
        if not schema_file.exists():
            typer.echo(f"Error: schema file not found: {schema_file}", err=True)
            raise typer.Exit(1)
        try:
            schema_hints = parse_schema_file(schema_file)
        except (ValueError, OSError) as exc:
            typer.echo(f"Error reading schema file: {exc}", err=True)
            raise typer.Exit(1)

    extra_csv_paths = [str(p) for p in (extra_csv or [])]

    try:
        llm_clients = _build_llm_clients(provider, narrator_provider)
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1)

    investigator_name = llm_clients.investigator.__class__.__name__
    narrator_name = llm_clients.narrator.__class__.__name__
    if llm_clients.narrator is llm_clients.investigator:
        typer.echo(f"Provider: {investigator_name} (investigator + narrator)")
    else:
        typer.echo(f"Provider: {investigator_name} (investigator), {narrator_name} (narrator)")
    typer.echo(f"Analyzing {csv_path} -> {output_dir}")

    try:
        run_agent(
            csv_path=str(csv_path),
            output_dir=str(output_dir),
            llm_client=llm_clients.investigator,
            narrator_client=llm_clients.narrator,
            missing_threshold=missing_threshold,
            investigation_budget=investigation_budget,
            schema_hints=schema_hints,
            extra_csv_paths=extra_csv_paths,
        )
    except Exception as exc:
        typer.echo(f"Agent run failed: {exc}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Report written to {output_dir}/report.md")
    typer.echo(f"Trace written to  {output_dir}/trace.jsonl")


def main() -> None:
    typer.run(analyze)
