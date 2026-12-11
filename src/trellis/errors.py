"""Exception hierarchy for Trellis."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime


class TrellisError(Exception):
    """Base exception for all Trellis errors."""

    def __init__(self, message: str, *, code: str = "TRELLIS_ERROR") -> None:
        self.message = message
        self.code = code
        super().__init__(message)


class ValidationError(TrellisError):
    """Raised when input validation fails.

    ``code`` is a short, stable identifier (e.g. ``"orphan_edge"``) used by
    :meth:`MutationExecutor._emit_rejection` as the ``reason`` field on the
    emitted ``MUTATION_REJECTED`` event. Defaults to the generic
    ``"VALIDATION_ERROR"`` for back-compat; handlers raising structured
    rejections should pass an explicit ``code`` so the audit trail names the
    actual failure.
    """

    def __init__(
        self,
        message: str,
        *,
        errors: list[str] | None = None,
        code: str = "VALIDATION_ERROR",
    ) -> None:
        self.errors: list[str] = errors or []
        super().__init__(message, code=code)


class ConfigError(TrellisError):
    """Raised when configuration is missing or malformed.

    Distinct from :class:`ValidationError` — config errors carry a
    ``setting`` hint pointing at the missing/wrong key (env var or
    YAML path) so operators can edit the right thing without tracing
    through the registry. The setting name is also the most useful
    grouping key in startup-aggregate error rendering.
    """

    def __init__(self, message: str, *, setting: str | None = None) -> None:
        self.setting = setting
        super().__init__(message, code="CONFIG_ERROR")


class BackendNotInstalledError(ConfigError):
    """Raised when a configured backend's optional Python extra is not installed.

    The POC-stage directive (see ``docs/design/plan-cleanup-silent-fallbacks.md``)
    forbids silent ``except ImportError: return None`` fallbacks: an operator
    who configures ``backend: arcadedb`` and then sees a SQLite store instead
    has no way to discover the missing extra. This exception names the
    backend and the install command so the fix is one line.

    A subclass of :class:`ConfigError` so existing startup-aggregation
    paths (``RegistryValidationError``) keep grouping it as a configuration
    problem rather than a runtime crash.
    """

    def __init__(
        self,
        *,
        backend_name: str,
        extra: str | None = None,
        package_name: str | None = None,
    ) -> None:
        self.backend_name = backend_name
        self.extra = extra
        self.package_name = package_name
        if extra:
            # Two spellings because the reader may hold a wheel or a checkout:
            # an editable install needs a source tree and fails without one.
            install_hint = (
                f"Run: pip install 'trellis-ai[{extra}]'"
                f' (in a source checkout: pip install -e ".[{extra}]")'
            )
        elif package_name:
            install_hint = f"Run: pip install {package_name}"
        else:
            install_hint = "Install the matching optional dependency for this backend."
        message = f"Backend {backend_name!r} is not installed. {install_hint}"
        super().__init__(message, setting=f"backend.{backend_name}")
        self.code = "BACKEND_NOT_INSTALLED"


class PublicReadBusyError(TrellisError):
    """A public-only read was refused because the process is at its limit.

    A caller that reads only ``public`` documents (an ``external`` key) is
    served by reading and ranking every public document it may see, which costs
    the same on every call and is not shaped by what the key asks for. The
    process therefore admits at most
    :data:`trellis.retrieve.public_rank.MAX_CONCURRENT_PUBLIC_READS` of them at
    once and refuses the rest immediately (no queue: a queue would hold a worker
    thread, which is what the limit protects). Only public reads are counted,
    so the refusal says nothing about hidden documents or other traffic.

    ``retry_after`` is the seconds a caller should wait: ``Retry-After`` on
    REST (HTTP 429); on MCP the seconds are in the error text only, because the
    wire carries the text and no ``data`` field.
    """

    def __init__(self, message: str, *, retry_after: int = 1) -> None:
        self.retry_after = retry_after
        super().__init__(message, code="PUBLIC_READ_BUSY")


class StoreError(TrellisError):
    """Raised when a storage operation fails."""

    def __init__(self, message: str, *, store: str | None = None) -> None:
        self.store = store
        super().__init__(message, code="STORE_ERROR")


class StoreDriverError(StoreError):
    """A database driver's error, raised by a store without the driver's text.

    Built by :func:`trellis.stores.driver_errors.store_error_from_driver`,
    chained from the driver's exception. The message names the store, the
    operation and ``error_class`` (the driver exception's class name) and
    nothing else, because a driver's message can carry a DSN, a host or row
    values. The driver's own error stays on ``__cause__``.

    ``retryable`` says whether running the same operation again can succeed:
    ``False`` for the DB-API classes that name a fault in the statement, the
    schema or the data (``ProgrammingError``, ``IntegrityError``,
    ``DataError``, ``NotSupportedError``), ``True`` for every other driver
    error, such as a lost connection or a pool timeout. It keeps
    ``code="STORE_ERROR"``, so a caller branching on that code is unchanged;
    the CLI exits ``EXIT_STORE`` and REST answers 503 when ``retryable``,
    else 409.
    """

    def __init__(
        self,
        message: str,
        *,
        store: str,
        error_class: str,
        retryable: bool,
    ) -> None:
        self.error_class = error_class
        self.retryable = retryable
        super().__init__(message, store=store)


class StoreWriteRefusedError(StoreError):
    """A file-backed store refused to rewrite a file it cannot safely replace.

    The shared parent of the two refusals a whole-file-rewriting store can
    make. Both mean the same thing to a caller — *this write did not
    happen, and the file on disk is unharmed* — so surfaces catch this base
    rather than enumerating subclasses, and both carry ``recovery``: the
    concrete shell command that clears the state, because an operator who
    hits this in a cron log needs the fix, not a diagnosis.

    The distinction between the subclasses is whether the *load* or the
    *file* is the problem, which is what tells an operator whether to
    inspect their file or simply retry.
    """

    def __init__(
        self,
        message: str,
        *,
        store: str | None = None,
        path: str | None = None,
        recovery: str | None = None,
    ) -> None:
        self.path = path
        self.recovery = recovery
        full = f"{message} {recovery}" if recovery else message
        super().__init__(full, store=store)
        self.code = "STORE_WRITE_REFUSED"


class DegradedStoreWriteError(StoreWriteRefusedError):
    """Raised when a write is refused because the store loaded degraded.

    A file-backed store that whole-file-rewrites on every write cannot
    honour a partial load: serialising what it managed to read and calling
    that the file destroys whatever it could not read. Degrading the *read*
    is often right — a corrupt hints file must not take retrieval down —
    but the same leniency applied to the *write* silently deletes the
    operator's data, and (for advisories) silently reverses every
    suppression the fitness loop had made.

    So the read degrades and the write refuses. Retrying will not help:
    the file has to be looked at.
    """

    def __init__(
        self,
        message: str,
        *,
        store: str | None = None,
        path: str | None = None,
        recovery: str | None = None,
    ) -> None:
        super().__init__(message, store=store, path=path, recovery=recovery)
        self.code = "DEGRADED_STORE_WRITE"


class StaleStoreWriteError(StoreWriteRefusedError):
    """Raised when the file changed after the store read it.

    The other half of the laundering primitive #413 describes. A degraded
    load is one way an in-memory view stops matching the file; **another
    process writing the file** is a second, and it produces the identical
    end state — a whole-file rewrite from a stale view, silently deleting
    whatever landed in between, with no error anywhere and every surface
    reporting normal.

    That is not hypothetical for the reference deployment: a host CLI and a
    containerised API write the same bind-mounted ``policies.json``, so
    "this store is the file's only writer" was never true. Unlike a
    degraded load this is **transient** — the fix is to re-read and redo
    the operation, so ``recovery`` names the command that shows current
    state rather than one that moves the file aside.
    """

    def __init__(
        self,
        message: str,
        *,
        store: str | None = None,
        path: str | None = None,
        recovery: str | None = None,
    ) -> None:
        super().__init__(message, store=store, path=path, recovery=recovery)
        self.code = "STALE_STORE_WRITE"


class NotFoundError(StoreError):
    """Raised when an entity is not found."""

    def __init__(self, *, entity_type: str, entity_id: str) -> None:
        self.entity_type = entity_type
        self.entity_id = entity_id
        super().__init__(f"{entity_type} not found: {entity_id}")
        self.code = "NOT_FOUND"


class MutationError(TrellisError):
    """Raised when a mutation operation fails."""

    def __init__(self, message: str, *, command_id: str | None = None) -> None:
        self.command_id = command_id
        super().__init__(message, code="MUTATION_ERROR")


class PolicyViolationError(MutationError):
    """Raised when a policy is violated."""

    def __init__(self, message: str, *, policy_id: str) -> None:
        self.policy_id = policy_id
        super().__init__(message)
        self.code = "POLICY_VIOLATION"


class HoldoutReadoutSealedError(PolicyViolationError):
    """The pack-holdout outcome readout was asked for before its horizon.

    ``TRELLIS_HOLDOUT_READOUT_AFTER`` seals the experiment's outcome figures
    (means, estimate, interval, p-value, the per-build table) until that
    instant, so the pre-registered analysis cannot be read early by accident.
    ``horizon`` is the instant the seal lifts, the one fact the refusal
    carries: nothing about the arms or their sizes rides it. Reads that show
    the experiment is running (``trellis analyze holdout --operational``) are
    not sealed.

    A :class:`PolicyViolationError`, so the CLI boundary exits
    ``EXIT_POLICY`` for it; the REST boundary answers HTTP 409
    (:func:`trellis_api.middleware._error_status`), not 403, because the
    refusal depends on the clock and not on the caller's credential.
    """

    def __init__(self, message: str, *, horizon: datetime) -> None:
        self.horizon = horizon
        super().__init__(message, policy_id="holdout_readout_horizon")
        self.code = "HOLDOUT_READOUT_SEALED"


class ApprovalRequiredError(MutationError):
    """Raised when an approval is needed."""

    def __init__(self, message: str, *, approval_id: str) -> None:
        self.approval_id = approval_id
        super().__init__(message)
        self.code = "APPROVAL_REQUIRED"


class IdempotencyError(MutationError):
    """Raised when a duplicate command is detected."""

    def __init__(self, *, idempotency_key: str) -> None:
        self.idempotency_key = idempotency_key
        super().__init__(f"Duplicate command: {idempotency_key}")
        self.code = "DUPLICATE_COMMAND"
