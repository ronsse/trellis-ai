"""Markdown handler — frontmatter, wikilinks, malformed input."""

from __future__ import annotations

import itertools

import pytest

from trellis.ingest_corpus.handlers import handler_for, supported_extensions
from trellis.ingest_corpus.handlers.markdown import (
    RESERVED_FRONTMATTER_KEYS,
    MarkdownHandler,
)
from trellis.mutate.evidence_pointer_keys import DOCUMENT_POINTER_REFUSALS
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis.retrieve.lifecycle import EVIDENCE_REF_KEY
from trellis.schemas.classification import LIFECYCLE_KEY

HANDLER = MarkdownHandler()


class TestRegistry:
    def test_markdown_extensions_are_registered(self):
        assert ".md" in supported_extensions()
        assert handler_for("notes/foo.md") is not None
        assert handler_for("notes/FOO.MD") is not None

    def test_unknown_extension_has_no_handler(self):
        assert handler_for("audio.mp3") is None
        assert handler_for("no_extension") is None


class TestFrontmatter:
    def test_frontmatter_becomes_metadata(self):
        text = "---\ntitle: My Note\ntags: [a, b]\n---\n\nBody text.\n"
        metadata, warnings = HANDLER.parse("note.md", text)
        assert warnings == []
        assert metadata["title"] == "My Note"
        assert metadata["tags"] == ["a", "b"]

    def test_no_frontmatter_yields_empty_metadata(self):
        metadata, warnings = HANDLER.parse("note.md", "Just a body.\n")
        assert metadata == {}
        assert warnings == []

    def test_yaml_dates_are_json_safe(self):
        text = "---\ndate: 2026-07-11\nwhen: 2026-07-11 09:00:00\n---\nBody.\n"
        metadata, _ = HANDLER.parse("note.md", text)
        assert metadata["date"] == "2026-07-11"
        assert isinstance(metadata["when"], str)

    def test_reserved_keys_are_namespaced(self):
        text = "---\nsource_path: /evil\nchunk_count: 99\n---\nBody.\n"
        metadata, _ = HANDLER.parse("note.md", text)
        assert "source_path" not in metadata
        assert metadata["frontmatter_source_path"] == "/evil"
        assert metadata["frontmatter_chunk_count"] == 99

    def test_a_domain_resolution_record_is_namespaced(self):
        """A note cannot plant the capture sweep's project record (#1448)."""
        text = (
            "---\ndomain_resolution:\n  raw: nowhere\n  resolved: nowhere\n"
            "  how: exact\n---\nBody.\n"
        )
        metadata, _ = HANDLER.parse("note.md", text)
        assert "domain_resolution" not in metadata
        assert metadata["frontmatter_domain_resolution"] == {
            "raw": "nowhere",
            "resolved": "nowhere",
            "how": "exact",
        }

    def test_the_reserved_literal_is_the_record_key(self):
        """The handler spells the key itself; it must be the one demotion reads."""
        assert DOMAIN_RESOLUTION_KEY in RESERVED_FRONTMATTER_KEYS

    def test_lifecycle_and_evidence_ref_are_namespaced(self):
        """A note cannot archive itself or name an evidence document."""
        text = (
            "---\nlifecycle:\n  state: archived\nevidence_ref: doc-elsewhere\n"
            "---\nBody.\n"
        )
        metadata, _ = HANDLER.parse("note.md", text)
        assert LIFECYCLE_KEY not in metadata
        assert EVIDENCE_REF_KEY not in metadata
        assert metadata["frontmatter_lifecycle"] == {"state": "archived"}
        assert metadata["frontmatter_evidence_ref"] == "doc-elsewhere"

    @pytest.mark.parametrize("reserved_first", [True, False])
    def test_a_literal_namespaced_key_beside_its_reserved_key_is_not_lost(
        self, reserved_first: bool
    ):
        """``lifecycle`` and ``frontmatter_lifecycle`` both survive, in either order.

        The reserved key's value is always at ``frontmatter_lifecycle``; the
        literal one moves one level out and the parse says so (#1456).
        """
        lines = ["lifecycle: from-reserved", "frontmatter_lifecycle: from-literal"]
        if not reserved_first:
            lines.reverse()
        metadata, warnings = HANDLER.parse(
            "note.md", "---\n" + "\n".join(lines) + "\n---\nBody.\n"
        )
        assert LIFECYCLE_KEY not in metadata
        assert metadata["frontmatter_lifecycle"] == "from-reserved"
        assert metadata["frontmatter_frontmatter_lifecycle"] == "from-literal"
        assert [w["kind"] for w in warnings] == ["frontmatter_key_collision"]

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            (
                [
                    "lifecycle: A",
                    "frontmatter_lifecycle: B",
                    "frontmatter_frontmatter_lifecycle: C",
                ],
                {
                    "frontmatter_lifecycle": "A",
                    "frontmatter_frontmatter_lifecycle": "B",
                    "frontmatter_frontmatter_frontmatter_lifecycle": "C",
                },
            ),
            (
                [
                    "lifecycle: A",
                    "frontmatter_lifecycle: B",
                    "frontmatter_frontmatter_lifecycle: C",
                    "frontmatter_frontmatter_frontmatter_lifecycle: D",
                ],
                {
                    "frontmatter_lifecycle": "A",
                    "frontmatter_frontmatter_lifecycle": "B",
                    "frontmatter_frontmatter_frontmatter_lifecycle": "C",
                    "frontmatter_frontmatter_frontmatter_frontmatter_lifecycle": "D",
                },
            ),
            (
                # A gap at depth 1: depth 2 keeps its own slot.
                ["lifecycle: A", "frontmatter_frontmatter_lifecycle: C"],
                {
                    "frontmatter_lifecycle": "A",
                    "frontmatter_frontmatter_lifecycle": "C",
                },
            ),
            (
                # No reserved key declared: nothing moves.
                ["frontmatter_lifecycle: B", "frontmatter_frontmatter_lifecycle: C"],
                {
                    "frontmatter_lifecycle": "B",
                    "frontmatter_frontmatter_lifecycle": "C",
                },
            ),
        ],
    )
    def test_any_depth_of_namespaced_keys_loses_nothing_in_any_order(
        self, lines: list[str], expected: dict[str, str]
    ):
        """Every value survives under its own key, the same for every line order."""
        outcomes = set()
        for perm in itertools.permutations(lines):
            metadata, warnings = HANDLER.parse(
                "note.md", "---\n" + "\n".join(perm) + "\n---\nBody.\n"
            )
            assert metadata == expected
            outcomes.add(
                (tuple(sorted(metadata.items())), tuple(w["detail"] for w in warnings))
            )
        assert len(outcomes) == 1

    def test_a_literal_namespaced_key_alone_is_stored_as_written(self):
        metadata, warnings = HANDLER.parse(
            "note.md", "---\nfrontmatter_lifecycle: mine\n---\nBody.\n"
        )
        assert metadata["frontmatter_lifecycle"] == "mine"
        assert "frontmatter_frontmatter_lifecycle" not in metadata
        assert warnings == []

    def test_the_reserved_literals_are_the_pointer_keys(self):
        """The handler spells them itself; they must be the keys serving reads."""
        assert {LIFECYCLE_KEY, EVIDENCE_REF_KEY} <= RESERVED_FRONTMATTER_KEYS
        assert {LIFECYCLE_KEY, EVIDENCE_REF_KEY} <= DOCUMENT_POINTER_REFUSALS.keys()

    def test_malformed_yaml_warns_and_continues(self):
        text = "---\ntitle: [unclosed\n---\nBody.\n"
        metadata, warnings = HANDLER.parse("note.md", text)
        assert metadata == {}
        assert len(warnings) == 1
        assert warnings[0]["kind"] == "malformed_frontmatter"

    def test_non_mapping_frontmatter_warns(self):
        text = "---\n- just\n- a list\n---\nBody.\n"
        metadata, warnings = HANDLER.parse("note.md", text)
        assert metadata == {}
        assert len(warnings) == 1
        assert warnings[0]["kind"] == "malformed_frontmatter"


class TestWikilinks:
    def test_wikilinks_are_collected_deduped_in_order(self):
        text = "See [[Alpha]], [[Beta|the beta]], [[Alpha]] and [[Gamma#sec]].\n"
        metadata, _ = HANDLER.parse("note.md", text)
        assert metadata["wikilinks"] == ["Alpha", "Beta", "Gamma"]

    def test_no_wikilinks_key_when_none_found(self):
        metadata, _ = HANDLER.parse("note.md", "No links here.\n")
        assert "wikilinks" not in metadata

    def test_wikilinks_in_frontmatter_are_not_body_links(self):
        text = "---\ntitle: t\n---\nBody [[Real Link]].\n"
        metadata, _ = HANDLER.parse("note.md", text)
        assert metadata["wikilinks"] == ["Real Link"]
