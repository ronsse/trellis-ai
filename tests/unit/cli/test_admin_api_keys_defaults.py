"""``trellis admin api-keys create --default-domain`` and ``set-defaults``.

The default is set at mint or later through the governed ``api_key.update``
operation, shown by ``list``, and every exit code is the same under
``--format json`` and text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from typer.testing import CliRunner

from tests.cli_output import assert_coloured, force_colour, plain
from trellis_cli import admin_api_keys as cli_api_keys
from trellis_cli.exit_codes import EXIT_OK, EXIT_VALIDATION
from trellis_cli.main import app as root_app

if TYPE_CHECKING:
    import pytest

runner = CliRunner()


def _invoke(args: list[str]):  # type: ignore[no-untyped-def]
    return runner.invoke(root_app, ["admin", *args])


def _init_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(tmp_path / "data"))
    init_result = _invoke(["init"])
    assert init_result.exit_code == EXIT_OK, init_result.output


def _create(*extra: str) -> dict:
    result = _invoke(
        [
            "api-keys",
            "create",
            "--name",
            "ci",
            "--scopes",
            "ingest",
            "--format",
            "json",
            *extra,
        ]
    )
    assert result.exit_code == EXIT_OK, result.output
    return json.loads(result.stdout)


def _listed(key_id: str) -> dict:
    listing = json.loads(_invoke(["api-keys", "list", "--format", "json"]).stdout)
    return {row["key_id"]: row for row in listing["keys"]}[key_id]


class TestCreate:
    def test_create_with_a_default_domain_stores_and_lists_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _init_stores(tmp_path, monkeypatch)
        payload = _create("--default-domain", "  platform ")
        assert payload["defaults"] == {"domain": "platform"}
        assert _listed(payload["key_id"])["defaults"] == {"domain": "platform"}

    def test_create_without_one_lists_as_before(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _init_stores(tmp_path, monkeypatch)
        payload = _create()
        assert "defaults" not in payload
        assert "defaults" not in _listed(payload["key_id"])

    def test_a_refused_default_mints_nothing_under_either_format(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _init_stores(tmp_path, monkeypatch)
        base = ["api-keys", "create", "--name", "ci", "--scopes", "read"]
        as_json = _invoke([*base, "--default-domain", "a\nb", "--format", "json"])
        as_text = _invoke([*base, "--default-domain", "a\nb"])
        assert as_json.exit_code == as_text.exit_code == EXIT_VALIDATION
        assert json.loads(as_json.stdout)["error"] == "validation_error"
        listing = json.loads(_invoke(["api-keys", "list", "--format", "json"]).stdout)
        assert listing["count"] == 0


class TestSetDefaults:
    def test_set_then_clear(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _init_stores(tmp_path, monkeypatch)
        key_id = _create()["key_id"]
        result = _invoke(
            ["api-keys", "set-defaults", key_id, "--domain", "data", "--format", "json"]
        )
        assert result.exit_code == EXIT_OK, result.output
        assert json.loads(result.stdout) == {
            "status": "updated",
            "key_id": key_id,
            "defaults": {"domain": "data"},
        }
        assert _listed(key_id)["defaults"] == {"domain": "data"}

        result = _invoke(["api-keys", "set-defaults", key_id, "--clear"])
        assert result.exit_code == EXIT_OK, result.output
        assert "Cleared defaults" in plain(result.stdout)
        assert "defaults" not in _listed(key_id)

    def test_text_output_names_the_value_verbatim(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _init_stores(tmp_path, monkeypatch)
        key_id = _create()["key_id"]
        monkeypatch.setenv("COLUMNS", "200")
        force_colour(monkeypatch, cli_api_keys)
        result = _invoke(["api-keys", "set-defaults", key_id, "--domain", "[b]x:y:"])
        assert result.exit_code == EXIT_OK, result.output
        assert_coloured(result.stdout)
        assert "default domain: [b]x:y:" in plain(result.stdout)
        listing = _invoke(["api-keys", "list"])
        assert listing.exit_code == EXIT_OK
        assert "[b]x:y:" in plain(listing.stdout)

    def test_the_operation_is_audited(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from trellis.stores.base.event_log import EventType
        from trellis_cli.stores import _get_registry

        _init_stores(tmp_path, monkeypatch)
        key_id = _create()["key_id"]
        result = _invoke(["api-keys", "set-defaults", key_id, "--domain", "data"])
        assert result.exit_code == EXIT_OK, result.output
        events = _get_registry().operational.event_log.get_events(
            event_type=EventType.API_KEY_UPDATED, limit=10
        )
        assert [e.payload["defaults"] for e in events] == [{"domain": "data"}]
        assert events[0].payload["updated_by"].startswith("cli:")

    def test_invalid_input_exits_the_same_under_both_formats(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _init_stores(tmp_path, monkeypatch)
        key_id = _create()["key_id"]
        for args in (
            [key_id],  # neither --domain nor --clear
            [key_id, "--domain", "x", "--clear"],
            [key_id, "--domain", "   "],
        ):
            as_json = _invoke(["api-keys", "set-defaults", *args, "--format", "json"])
            as_text = _invoke(["api-keys", "set-defaults", *args])
            assert as_json.exit_code == as_text.exit_code == EXIT_VALIDATION, args
            assert json.loads(as_json.stdout)["error"] == "validation_error"
        assert "defaults" not in _listed(key_id)

    def test_unknown_or_revoked_key_exits_the_same_under_both_formats(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _init_stores(tmp_path, monkeypatch)
        revoked = _create()["key_id"]
        assert _invoke(["api-keys", "revoke", revoked]).exit_code == EXIT_OK
        for key_id, reason in (
            ("000000000000", "unknown_key_id"),
            (revoked, "already_revoked"),
        ):
            args = ["api-keys", "set-defaults", key_id, "--domain", "x"]
            as_json = _invoke([*args, "--format", "json"])
            as_text = _invoke(args)
            assert as_json.exit_code == as_text.exit_code == EXIT_VALIDATION
            payload = json.loads(as_json.stdout)
            assert payload["error"] == reason
            assert payload["key_id"] == key_id
