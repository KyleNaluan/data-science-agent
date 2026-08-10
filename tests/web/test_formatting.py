"""inline_markdown: the web view's rendering of report.builder's small,
fixed markdown vocabulary (bold, code spans, whole-string italics)."""

from __future__ import annotations

from markupsafe import Markup

from ds_agent_web.formatting import inline_markdown


class TestInlineMarkdown:
    def test_bold(self):
        assert inline_markdown("**id**: assumed identifier") == Markup(
            "<strong>id</strong>: assumed identifier"
        )

    def test_code_span(self):
        assert inline_markdown("type `identifier`") == Markup("type <code>identifier</code>")

    def test_whole_string_italic_placeholder(self):
        assert inline_markdown("_Not yet analyzed in this run._") == Markup(
            "<em>Not yet analyzed in this run.</em>"
        )

    def test_empty_and_none_are_empty_markup(self):
        assert inline_markdown("") == Markup("")
        assert inline_markdown(None) == Markup("")

    def test_html_in_source_data_is_escaped_not_executed(self):
        # A column name is uploaded-CSV-controlled content (ADR-0002 keeps
        # rows, not headers, out of scope) -- this must never become live
        # markup.
        rendered = inline_markdown("**<script>alert(1)</script>**")
        assert "<script>" not in rendered
        assert "&lt;script&gt;" in rendered

    def test_plain_text_is_unaffected(self):
        assert inline_markdown("no markdown here") == Markup("no markdown here")

    def test_an_underscore_inside_a_word_is_not_treated_as_italics(self):
        # Column names can legitimately contain underscores; only a whole
        # string wrapped end-to-end in underscores is a placeholder.
        assert inline_markdown("id_column is fine") == Markup("id_column is fine")
