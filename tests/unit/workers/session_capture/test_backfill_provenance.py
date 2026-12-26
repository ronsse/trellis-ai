"""The backfill writes a record only onto a row the sweep shaped (#1448).

``backfill-project-records`` selects rows by the ``capture:`` prefix and joins
each by ``metadata.session_id``. Callers can no longer write there, but rows
written before that could be anyone's, so the backfill also requires the marks
every sweep write leaves (``source_system`` equal to the id's source, and a
``source_path`` naming the row's own ``session_id``), on the first read and on
the re-read. A row without them is ``not_a_capture``.

Defective subjects: drop the first-read check (the planted rows are written);
drop the re-read check (the reshaped row is written).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.capture_namespace import (
    OWN_SESSION,
    PLANTED_ID,
    SOURCE,
    VICTIM_SESSION,
    run_backfill,
    sweep_capture,
    write_both_sessions,
)
from trellis.ops.domain_resolution import (
    DOMAIN_RESOLUTION_KEY,
    clear_domain_vocabulary_cache,
)
from trellis.stores.registry import StoreRegistry
from trellis_workers.session_capture import backfill
from trellis_workers.session_capture.backfill import (
    NOT_A_CAPTURE,
    OUTCOMES,
    WRITTEN,
)


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StoreRegistry:
    clear_domain_vocabulary_cache()
    monkeypatch.setattr(backfill, "is_ephemeral_project", lambda _p, _r: False)
    reg = StoreRegistry(stores_dir=tmp_path / "stores")
    yield reg
    reg.close()
    clear_domain_vocabulary_cache()


def _plant(registry: StoreRegistry, metadata: dict[str, Any]) -> None:
    """A row as a caller door could write it before #1448."""
    registry.knowledge.document_store.put(PLANTED_ID, "planted text " * 10, metadata)


def test_the_outcome_is_in_the_closed_set() -> None:
    assert NOT_A_CAPTURE == "not_a_capture"
    assert NOT_A_CAPTURE in OUTCOMES
    assert len(set(OUTCOMES)) == len(OUTCOMES)


@pytest.mark.parametrize(
    "metadata",
    [
        {"session_id": VICTIM_SESSION},
        {"session_id": VICTIM_SESSION, "source_system": SOURCE},
        {"session_id": VICTIM_SESSION, "source_path": f"session/{VICTIM_SESSION}#0"},
        {
            "session_id": VICTIM_SESSION,
            "source_system": "other-source",
            "source_path": f"session/{VICTIM_SESSION}#0",
        },
        {
            "session_id": VICTIM_SESSION,
            "source_system": SOURCE,
            "source_path": f"session/{OWN_SESSION}#0",
        },
    ],
    ids=["bare", "no_path", "no_source", "wrong_source", "path_names_another"],
)
def test_a_planted_row_without_the_sweeps_marks_gets_no_record(
    registry: StoreRegistry, tmp_path: Path, metadata: dict[str, Any]
) -> None:
    root = write_both_sessions(tmp_path)
    own = sweep_capture(registry)
    _plant(registry, metadata)

    report = run_backfill(registry, root)

    assert report.outcomes[NOT_A_CAPTURE] == 1
    assert report.outcomes[WRITTEN] == 1  # the sweep's own row
    store = registry.knowledge.document_store
    assert DOMAIN_RESOLUTION_KEY not in store.get(PLANTED_ID)["metadata"]
    assert store.get(own)["metadata"][DOMAIN_RESOLUTION_KEY]["raw"] == "gadget-app"


def test_a_caller_re_point_that_left_source_path_is_not_a_capture(
    registry: StoreRegistry, tmp_path: Path
) -> None:
    """The variant: a pre-#1448 re-put changed ``session_id`` only."""
    root = write_both_sessions(tmp_path)
    doc_id = sweep_capture(registry)
    store = registry.knowledge.document_store
    row = store.get(doc_id)
    store.put(doc_id, row["content"], {**row["metadata"], "session_id": VICTIM_SESSION})

    report = run_backfill(registry, root)

    assert report.outcomes[NOT_A_CAPTURE] == 1
    assert DOMAIN_RESOLUTION_KEY not in store.get(doc_id)["metadata"]


def test_a_row_that_copied_the_shape_is_not_caught(
    registry: StoreRegistry, tmp_path: Path
) -> None:
    """The documented limit: the marks are not proof of authorship."""
    root = write_both_sessions(tmp_path)
    _plant(
        registry,
        {
            "session_id": VICTIM_SESSION,
            "source_system": SOURCE,
            "source_path": f"session/{VICTIM_SESSION}#0",
        },
    )

    report = run_backfill(registry, root)

    assert report.outcomes[WRITTEN] == 1
    record = registry.knowledge.document_store.get(PLANTED_ID)["metadata"]
    assert record[DOMAIN_RESOLUTION_KEY]["raw"] == "widget-app"


def test_a_row_reshaped_before_the_re_read_is_not_a_capture(
    registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = write_both_sessions(tmp_path)
    doc_id = sweep_capture(registry)
    store = registry.knowledge.document_store
    computed = backfill._computed_record

    def reshaped_meanwhile(*args: Any) -> Any:
        result = computed(*args)
        row = store.get(doc_id)
        meta = {k: v for k, v in row["metadata"].items() if k != "source_path"}
        store.put(doc_id, row["content"], meta, preserve_updated_at=True)
        return result

    monkeypatch.setattr(backfill, "_computed_record", reshaped_meanwhile)

    report = run_backfill(registry, root)

    assert report.outcomes[NOT_A_CAPTURE] == 1
    assert report.outcomes[WRITTEN] == 0
    assert DOMAIN_RESOLUTION_KEY not in store.get(doc_id)["metadata"]


def test_a_dry_run_counts_a_planted_row_as_not_a_capture(
    registry: StoreRegistry, tmp_path: Path
) -> None:
    """A dry run never re-reads, so the first-read check alone decides it."""
    root = write_both_sessions(tmp_path)
    _plant(registry, {"session_id": VICTIM_SESSION})

    report = backfill.backfill_project_records(
        registry, transcripts_root=root, source_system=SOURCE, apply=False
    )

    assert report.outcomes[NOT_A_CAPTURE] == 1
    assert report.outcomes["would_write"] == 0
    assert report.by_resolved == {}
