from __future__ import annotations

from dataclasses import asdict, dataclass


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint write or retraction sees a stale lock_version."""


class IdempotencyConflictError(ValueError):
    """Raised when an existing batch_key is reused with a mismatched payload digest."""


class RetractionNotFoundError(KeyError):
    """Raised when attempting to retract an unknown or already retracted shard."""


@dataclass(frozen=True)
class RuleVersionRecord:
    """Persisted steam normalization rule version entry.

    ``rule_seq`` is a monotonic first-seen sequence number assigned at
    registration time. It defines the total rule-recency order used to
    prevent older-rule weights from superseding newer-rule checkpoints.
    """

    rule_version: str
    spec_json: str
    is_active: bool
    created_at_ms: int
    rule_seq: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointRecord:
    """Versioned tow calibration checkpoint snapshot in SQLite WAL storage.

    ``origin_checkpoint_id`` is set only on restore copies created by a
    retraction: it points at the checkpoint the calibration content was
    copied from, forming the derivation chain used by recursive rollback.
    """

    checkpoint_id: str
    line_id: str
    rule_version: str
    lock_version: int
    intercept: float
    coefficients: tuple[float, ...]
    moments_digest: str
    active_count: int
    status: str
    parent_checkpoint_id: str | None
    created_at_ms: int
    origin_checkpoint_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["coefficients"] = list(self.coefficients)
        return data


@dataclass(frozen=True)
class CommitReceipt:
    """Idempotent commit receipt returned after persisting a calibration batch.

    ``applied_as_active`` is False when the commit was recorded with status
    ``stale`` because its rule version is older than the rule version of the
    currently active checkpoint (old-rule weights never topple newer-rule
    results). ``active_rule_version`` names the rule version that remained /
    became active, so callers can reconcile without an extra round trip.
    """

    batch_key: str
    checkpoint_id: str
    line_id: str
    lock_version: int
    rule_version: str
    payload_hash: str
    replayed: bool
    shard_ids: tuple[str, ...]
    committed_at_ms: int
    applied_as_active: bool = True
    active_rule_version: str | None = None

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["shard_ids"] = list(self.shard_ids)
        return data


@dataclass(frozen=True)
class RetractReceipt:
    """Receipt describing atomic rollback after retracting a late shard."""

    retract_key: str
    shard_id: str
    line_id: str
    previous_checkpoint_id: str
    restored_checkpoint_id: str
    new_lock_version: int
    replayed: bool
    retracted_at_ms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
