"""``trellis admin reextract-memories`` — repair memories whose extraction was lost.

``trellis analyze health`` lists, under ``memory_extraction.lost_document_ids``,
memories stored without any extracted entity. Saving one again cannot repair
it (the exact-hash dedup answers "already exists"), so this command re-runs the
save path's extraction over the stored row. The logic, the eligibility rules
and what makes a second run a no-op are in
:mod:`trellis.extract.memory_reextract`.

**Dry run by default.** Without ``--apply`` no extractor is built, no LLM is
called and nothing is written; the report says how many documents would be
sent and over how many characters, the basis of the LLM spend.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import typer
from rich.markup import escape

from trellis.extract.memory_reextract import (
    DEFAULT_GRAPH_SCAN_LIMIT,
    reextract_memories,
)
from trellis_cli.exit_codes import EXIT_STORE, EXIT_VALIDATION
from trellis_cli.output import build_console
from trellis_cli.stores import _get_registry

if TYPE_CHECKING:
    from rich.console import Console


def register(admin_app: typer.Typer) -> None:
    """Attach the ``reextract-memories`` command to the admin Typer app."""

    @admin_app.command("reextract-memories")
    def reextract_memories_command(
        doc_id: list[str] = typer.Option(  # noqa: B008
            [],
            "--doc-id",
            help="A memory document to re-extract. Repeatable.",
        ),
        lost: bool = typer.Option(
            False,
            "--lost",
            help=(
                "Select the documents `trellis analyze health` reports as lost "
                "(memory_extraction.lost_document_ids, uncapped)."
            ),
        ),
        days: int = typer.Option(
            7, "--days", min=1, help="Health window for --lost, as in analyze health."
        ),
        limit: int | None = typer.Option(
            None, "--limit", min=1, help="Consider at most this many documents."
        ),
        apply: bool = typer.Option(
            False,
            "--apply",
            help="Re-extract for real. Without it nothing is sent or written.",
        ),
        force: bool = typer.Option(
            False,
            "--force",
            help=(
                "Re-extract a document that is not lost: one whose extraction "
                "already succeeded or that an entity already links to. Can "
                "mint duplicates of the entities an earlier pass created."
            ),
        ),
        graph_scan_limit: int = typer.Option(
            DEFAULT_GRAPH_SCAN_LIMIT,
            "--graph-scan-limit",
            min=1,
            help="Doc-linked graph nodes read for the already-extracted check.",
        ),
        output_format: str = typer.Option(
            "text", "--format", help="Output format: text or json."
        ),
    ) -> None:
        """Re-run entity extraction for memories whose extraction was lost."""
        if output_format not in ("text", "json"):
            typer.echo(
                f"Unsupported --format {output_format!r}; expected one of: text, json"
            )
            raise typer.Exit(code=EXIT_VALIDATION)
        if not doc_id and not lost:
            message = "Name documents with --doc-id, or select --lost."
            if output_format == "json":
                typer.echo(json.dumps({"status": "error", "message": message}))
            else:
                build_console().print(f"[red]{message}[/red]")
            raise typer.Exit(code=EXIT_VALIDATION)

        report = reextract_memories(
            _get_registry(),
            doc_ids=doc_id,
            lost=lost,
            days=days,
            limit=limit,
            apply=apply,
            force=force,
            graph_scan_limit=graph_scan_limit,
        )
        failed = report.failed > 0
        payload = {"status": "partial" if failed else "ok", **report.to_dict()}

        if output_format == "json":
            typer.echo(json.dumps(payload))
        else:
            _render(payload, console=build_console())

        if failed:
            raise typer.Exit(code=EXIT_STORE)


def _render(payload: dict[str, Any], *, console: Console) -> None:
    """Per-document lines, then totals. Ids are escaped: they are copyable."""
    totals = payload["totals"]
    mode = "dry run" if payload["dry_run"] else "applied"
    console.print(f"[bold]Re-extract memories[/bold] ({mode})")
    if payload["lost_scan_truncated"]:
        console.print(
            "  [yellow]The lost-document read was capped; older losses may "
            "be missing from the selection.[/yellow]"
        )
    for row in payload["documents"]:
        written = ""
        if row["entities_written"] or row["edges_written"]:
            written = (
                f" ({row['entities_written']} entities, {row['edges_written']} edges)"
            )
        if row.get("linked_entities"):
            written += " [yellow](already has linked entities; inspect first)[/yellow]"
        console.print(f"  {escape(row['doc_id'])}  {escape(row['status'])}{written}")
    console.print(
        f"  Selected {totals['selected']}"
        f" ({totals['not_considered']} past --limit not considered)"
    )
    if payload["dry_run"]:
        verb, documents, characters = (
            "would send",
            totals["eligible_documents"],
            totals["eligible_characters"],
        )
    else:
        # Only what reached the extractor: a document that failed before the
        # send (extraction off, no extractor) was not sent.
        verb, documents, characters = (
            "sent",
            totals["sent_documents"],
            totals["sent_characters"],
        )
    console.print(
        f"  Extraction {verb}: {documents} document(s), {characters} characters"
    )
    if not payload["dry_run"]:
        console.print(
            f"  Written: {totals['entities_written']} entities,"
            f" {totals['edges_written']} edges; {totals['failed']} failed"
        )
