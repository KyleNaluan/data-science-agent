"""Renders the inline markdown that `report.builder`/`report.renderer` write
into `Finding.text`/`.detail` and `SectionBody.lead`/`.empty_text` (bold
`**column**`, code spans `` `type` ``, and whole-string italic placeholders
like `_Not yet analyzed in this run._`) as the equivalent HTML, for the one
other view of the same `ReportModel` content besides markdown (CLAUDE.md:
"markdown is one view of it").

Not a general markdown parser -- report.builder's vocabulary is this small
and fixed, so a minimal formatter is what the content actually needs versus
adding a markdown-library dependency for three constructs.

Security note: every value passing through here can originate in a
column name or category level from an uploaded CSV (ADR-0002 keeps rows out
of the LLM's context, not out of the report a browser renders), so this
always escapes first and only re-introduces markup for the patterns it
recognizes -- never via `| safe` on unescaped input.
"""

from __future__ import annotations

import re

from markupsafe import Markup, escape

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_CODE_RE = re.compile(r"`([^`]+?)`")


def inline_markdown(text: str | None) -> Markup:
    if not text:
        return Markup("")

    escaped = str(escape(text))

    # A placeholder/empty-state string is always wrapped end-to-end in a
    # single underscore pair (model.PLACEHOLDER, builder.NO_*_TEXT,
    # renderer.NO_CORRELATIONS_TEXT) -- never embedded mid-sentence, so this
    # check is unambiguous and doesn't need a general italics regex (which
    # would misfire on an underscore inside a column name like `id_column`).
    if len(escaped) > 1 and escaped.startswith("_") and escaped.endswith("_"):
        escaped = f"<em>{escaped[1:-1]}</em>"

    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = _CODE_RE.sub(r"<code>\1</code>", escaped)
    return Markup(escaped)
