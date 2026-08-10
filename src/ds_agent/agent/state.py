import operator
from typing import Annotated, Any

from typing_extensions import TypedDict

from ..report.model import ReportModel


class AgentState(TypedDict):
    csv_path: str
    output_dir: str
    df: Any  # pd.DataFrame — lives in memory only, never sent to LLM
    tool_results: dict  # {tool_name: tool_output_dict}
    trace_entries: Annotated[list[dict], operator.add]
    report_model: ReportModel | None  # structured report; markdown is one view of it
    report: str
    flagged_assumptions: Annotated[list[dict], operator.add]
    extra_csv_paths: list[str]  # additional CSVs for multi-CSV join (issue #8)
    executive_summary: str | None  # Phase B's closing synthesis (ADR-0003)
    # Phase B's hypothesis -> tool -> evidence -> verdict records (issue D2).
    # Each entry: hypothesis, tool_name, tool_args, evidence, verdict,
    # verdict_status (confirmed / refuted / inconclusive, from the model's
    # explicit verdict marker), executed (False when proposed but dropped by
    # the call budget).
    investigations: list[dict]
