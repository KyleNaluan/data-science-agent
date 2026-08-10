# Data Science Agent

An agentic system that runs end-to-end data science workflows over CSV inputs — EDA, modeling, and reporting — reasoning step-by-step rather than executing a fixed pipeline.

## Language

**Tool**:
A predefined Python function with structured arguments that the agent invokes during the Act phase of its reasoning loop to perform a concrete operation (e.g. compute a correlation matrix, detect outliers). The agent selects which tool to call and with what arguments; it does not generate or execute arbitrary code in V1. Tool outputs are restricted to column-level aggregates (schema, stats, value counts) — never row-level data that ties multiple fields together (see ADR-0002).
_Avoid_: Action (that's the loop phase, not the unit of execution), code-gen, free-form code execution

**Sweep**:
The deterministic first phase of a run: the fixed tools execute in dependency order in plain Python, with no LLM involved. Produces the baseline report on its own, so a run with no model configured still yields every fixed section (see ADR-0003).
_Avoid_: calling it the analysis loop — the sweep does not loop or decide anything

**Investigation**:
The second phase: the agent spends a bounded budget of follow-up tool calls on questions the sweep raised, stating a hypothesis before each call so the result is recorded as hypothesis → tool → evidence → verdict whichever way it lands. This is where the agent's judgement lives; the sweep is where its thoroughness lives.
_Avoid_: using it for any single tool call — an investigation is the hypothesis and its answer, not the call

**Uncertainty trigger**:
A condition detected during EDA (e.g. missing-value rate above threshold, ambiguous column type, dataset too small for statistical conclusions) that requires either a human checkpoint or a flagged assumption before the agent proceeds.

**Human checkpoint**:
An interactive pause where the agent surfaces an uncertainty trigger as a question and waits for the user's answer before proceeding. Only occurs in interactive (TTY) sessions.
_Avoid_: using "checkpoint" for the non-interactive case — that's a flagged assumption, not a checkpoint.

**Report model**:
The structured form of a report — sections, column profiles, findings and chart references — that the graph populates and that every presentation of the report is rendered from. Markdown is one view of it; the web layer is another. A statement the report makes exists as a `Finding` in the model first and as text second.
_Avoid_: treating `report.md` as the report, or reading a report back by parsing markdown

**Checkpoint handler**:
How a particular run answers an uncertainty trigger — asking a person at a terminal, applying the documented default unattended, or pausing the run for a web client to answer (the web layer's `WebHandler`). Whether a trigger fires is a property of the data; how it is answered is a property of the run, and the handler is where that second decision lives.
_Avoid_: treating "interactive or not" as the full space of answers — that is two handlers, not the concept

**Flagged assumption**:
The default decision the agent makes when an uncertainty trigger fires during a non-interactive run. The agent proceeds using this default and records it in the report's data-quality/uncertainty section for later human review, rather than pausing.
_Avoid_: silent default, auto-resolution
