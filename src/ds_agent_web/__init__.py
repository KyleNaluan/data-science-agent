"""The web layer (Phase 4): a thin FastAPI/HTMX service over the existing
`ds_agent` engine.

Nothing in this package re-implements analysis: it uploads CSVs, triggers
`ds_agent.agent.graph.build_graph` runs, streams their progress, and renders
the same `ReportModel` the CLI's markdown renderer consumes. `ds_agent`
remains the single source of truth for the graph and the report; this
package only adds HTTP, storage, and templates around it.
"""
