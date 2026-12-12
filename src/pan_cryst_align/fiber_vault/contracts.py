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
    """Persisted steam normalization rule version entry."""

    rule_version: str
    spec_json: str
    is_active: bool
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointRecord:
    """Versioned tow calibration checkpoint snapshot in SQLite WAL storage."""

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

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["coefficients"] = list(self.coefficients)
        return data


@dataclass(frozen=True)
class CommitReceipt:
    """Idempotent commit receipt returned after persisting a calibration batch."""

    batch_key: str
    checkpoint_id: str
    line_id: str
    lock_version: int
    rule_version: str
    payload_hash: str
    replayed: bool
    shard_ids: tuple[str, ...]
    committed_at_ms: int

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
