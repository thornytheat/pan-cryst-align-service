from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Sequence

from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.stretch_accum.contracts import CalibrationWeights

from .contracts import (
    CheckpointRecord,
    CommitReceipt,
    IdempotencyConflictError,
    OptimisticLockError,
    RetractReceipt,
    RetractionNotFoundError,
    RuleVersionRecord,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rule_versions (
    rule_version TEXT PRIMARY KEY, spec_json TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS tow_checkpoints (
    checkpoint_id TEXT PRIMARY KEY, line_id TEXT NOT NULL, rule_version TEXT NOT NULL,
    lock_version INTEGER NOT NULL, intercept REAL NOT NULL, coefficients_json TEXT NOT NULL,
    moments_digest TEXT NOT NULL, active_count INTEGER NOT NULL, status TEXT NOT NULL,
    parent_checkpoint_id TEXT, created_at_ms INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_ckpt_line_lock ON tow_checkpoints(line_id, lock_version);
CREATE TABLE IF NOT EXISTS commit_receipts (
    batch_key TEXT PRIMARY KEY, checkpoint_id TEXT NOT NULL, line_id TEXT NOT NULL,
    lock_version INTEGER NOT NULL, rule_version TEXT NOT NULL, payload_hash TEXT NOT NULL,
    shard_ids_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS shard_ledger (
    shard_id TEXT PRIMARY KEY, line_id TEXT NOT NULL, checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT, retracted INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS retract_receipts (
    retract_key TEXT PRIMARY KEY, shard_id TEXT NOT NULL, line_id TEXT NOT NULL,
    previous_checkpoint_id TEXT NOT NULL, restored_checkpoint_id TEXT NOT NULL,
    new_lock_version INTEGER NOT NULL, retracted_at_ms INTEGER NOT NULL
);
"""


def _now_ms() -> int:
    return int(time.time() * 1000)


def _payload_hash(line_id: str, weights: CalibrationWeights, shard_ids: Sequence[str]) -> str:
    raw = json.dumps(
        {"line_id": line_id, "rv": weights.rule_version, "d": weights.moments_digest, "s": sorted(shard_ids)},
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class FiberVaultService:
    """SQLite WAL transactional store for rules, checkpoints, receipts, and rollbacks."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        if db_path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute("PRAGMA busy_timeout=5000;")
        cur.executescript(SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def register_rule(self, spec: NormRuleSpec, activate: bool = True) -> RuleVersionRecord:
        now, spec_json = _now_ms(), json.dumps(spec.to_dict(), sort_keys=True)
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            if activate:
                cur.execute("UPDATE rule_versions SET is_active = 0;")
            cur.execute(
                "INSERT INTO rule_versions(rule_version, spec_json, is_active, created_at_ms) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(rule_version) DO UPDATE SET spec_json=excluded.spec_json, "
                "is_active=CASE WHEN excluded.is_active=1 THEN 1 ELSE rule_versions.is_active END",
                (spec.rule_version, spec_json, int(activate), now),
            )
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise
        return RuleVersionRecord(spec.rule_version, spec_json, activate, now)

    def list_rules(self) -> list[RuleVersionRecord]:
        rows = self._conn.execute(
            "SELECT rule_version, spec_json, is_active, created_at_ms FROM rule_versions ORDER BY created_at_ms ASC, rule_version ASC"
        ).fetchall()
        return [RuleVersionRecord(str(r[0]), str(r[1]), bool(r[2]), int(r[3])) for r in rows]

    def get_active_rule(self) -> RuleVersionRecord | None:
        r = self._conn.execute(
            "SELECT rule_version, spec_json, is_active, created_at_ms FROM rule_versions WHERE is_active = 1 LIMIT 1"
        ).fetchone()
        return None if r is None else RuleVersionRecord(str(r[0]), str(r[1]), True, int(r[3]))

    def _to_ckpt(self, r: sqlite3.Row) -> CheckpointRecord:
        return CheckpointRecord(
            str(r["checkpoint_id"]), str(r["line_id"]), str(r["rule_version"]), int(r["lock_version"]),
            float(r["intercept"]), tuple(float(v) for v in json.loads(str(r["coefficients_json"]))),
            str(r["moments_digest"]), int(r["active_count"]), str(r["status"]),
            None if r["parent_checkpoint_id"] is None else str(r["parent_checkpoint_id"]),
            int(r["created_at_ms"]),
        )

    def get_active_checkpoint(self, line_id: str) -> CheckpointRecord | None:
        row = self._conn.execute(
            "SELECT * FROM tow_checkpoints WHERE line_id = ? AND status = 'active' ORDER BY lock_version DESC LIMIT 1",
            (line_id,),
        ).fetchone()
        return None if row is None else self._to_ckpt(row)

    def list_checkpoints(self, line_id: str | None = None, limit: int = 50) -> list[CheckpointRecord]:
        sql = (
            "SELECT * FROM tow_checkpoints WHERE line_id = ? ORDER BY lock_version DESC LIMIT ?"
            if line_id
            else "SELECT * FROM tow_checkpoints ORDER BY created_at_ms DESC, lock_version DESC LIMIT ?"
        )
        args = (line_id, limit) if line_id else (limit,)
        return [self._to_ckpt(r) for r in self._conn.execute(sql, args).fetchall()]

    def commit_checkpoint(
        self, batch_key: str, line_id: str, weights: CalibrationWeights, active_count: int,
        shard_ids: Sequence[str], expected_lock_version: int | None = None, payload_hash: str | None = None,
    ) -> CommitReceipt:
        p_hash, now = payload_hash or _payload_hash(line_id, weights, shard_ids), _now_ms()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            old = cur.execute("SELECT * FROM commit_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            if old is not None:
                if str(old["payload_hash"]) != p_hash:
                    raise IdempotencyConflictError(f"batch_key '{batch_key}' already committed with different payload")
                cur.execute("COMMIT;")
                return CommitReceipt(
                    str(old["batch_key"]), str(old["checkpoint_id"]), str(old["line_id"]),
                    int(old["lock_version"]), str(old["rule_version"]), str(old["payload_hash"]),
                    True, tuple(json.loads(str(old["shard_ids_json"]))), int(old["committed_at_ms"]),
                )

            latest = cur.execute(
                "SELECT checkpoint_id, lock_version FROM tow_checkpoints WHERE line_id = ? ORDER BY lock_version DESC LIMIT 1",
                (line_id,),
            ).fetchone()
            cur_lock = int(latest["lock_version"]) if latest else 0
            parent_id = str(latest["checkpoint_id"]) if latest else None
            if expected_lock_version is not None and cur_lock != expected_lock_version:
                raise OptimisticLockError(f"Optimistic lock mismatch on '{line_id}': expected {expected_lock_version}, actual {cur_lock}")

            new_lock = cur_lock + 1
            ckpt_id = f"ckpt-{line_id}-v{new_lock:05d}"
            cur.execute("UPDATE tow_checkpoints SET status = 'superseded' WHERE line_id = ? AND status = 'active'", (line_id,))
            cur.execute(
                "INSERT INTO tow_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
                (ckpt_id, line_id, weights.rule_version, new_lock, float(weights.intercept),
                 json.dumps(list(weights.coefficients)), weights.moments_digest, int(active_count), parent_id, now),
            )
            uniq_shards = tuple(dict.fromkeys(shard_ids))
            for sid in uniq_shards:
                cur.execute(
                    "INSERT INTO shard_ledger VALUES (?, ?, ?, ?, 0, ?) ON CONFLICT(shard_id) DO UPDATE SET "
                    "checkpoint_id=excluded.checkpoint_id, parent_checkpoint_id=excluded.parent_checkpoint_id, retracted=0",
                    (sid, line_id, ckpt_id, parent_id, now),
                )
            cur.execute(
                "INSERT INTO commit_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_key, ckpt_id, line_id, new_lock, weights.rule_version, p_hash, json.dumps(list(uniq_shards)), now),
            )
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise
        return CommitReceipt(batch_key, ckpt_id, line_id, new_lock, weights.rule_version, p_hash, False, uniq_shards, now)

    def retract_shard(
        self, retract_key: str, shard_id: str, expected_lock_version: int | None = None,
    ) -> RetractReceipt:
        now = _now_ms()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            old = cur.execute("SELECT * FROM retract_receipts WHERE retract_key = ?", (retract_key,)).fetchone()
            if old is not None:
                cur.execute("COMMIT;")
                return RetractReceipt(
                    str(old["retract_key"]), str(old["shard_id"]), str(old["line_id"]),
                    str(old["previous_checkpoint_id"]), str(old["restored_checkpoint_id"]),
                    int(old["new_lock_version"]), True, int(old["retracted_at_ms"]),
                )

            ledger = cur.execute("SELECT * FROM shard_ledger WHERE shard_id = ? AND retracted = 0", (shard_id,)).fetchone()
            if ledger is None:
                raise RetractionNotFoundError(f"Shard '{shard_id}' not found or already retracted")
            line_id, aff_ckpt, parent_id = str(ledger["line_id"]), str(ledger["checkpoint_id"]), ledger["parent_checkpoint_id"]

            latest = cur.execute(
                "SELECT * FROM tow_checkpoints WHERE line_id = ? ORDER BY lock_version DESC LIMIT 1", (line_id,)
            ).fetchone()
            if latest is None:
                raise RetractionNotFoundError(f"No checkpoints found for line '{line_id}'")
            cur_lock = int(latest["lock_version"])
            if expected_lock_version is not None and cur_lock != expected_lock_version:
                raise OptimisticLockError(f"Optimistic lock mismatch on retract '{line_id}': expected {expected_lock_version}, actual {cur_lock}")

            parent = (
                cur.execute("SELECT * FROM tow_checkpoints WHERE checkpoint_id = ?", (str(parent_id),)).fetchone()
                if parent_id is not None else None
            )
            new_lock = cur_lock + 1
            restored_id = f"ckpt-{line_id}-v{new_lock:05d}"
            cur.execute("UPDATE shard_ledger SET retracted = 1 WHERE shard_id = ?", (shard_id,))
            cur.execute(
                "UPDATE tow_checkpoints SET status = 'rolled_back' WHERE checkpoint_id = ? OR (line_id = ? AND status = 'active')",
                (aff_ckpt, line_id),
            )
            if parent is not None:
                vals = (
                    restored_id, line_id, str(parent["rule_version"]), new_lock, float(parent["intercept"]),
                    str(parent["coefficients_json"]), str(parent["moments_digest"]), int(parent["active_count"]),
                    str(parent["checkpoint_id"]), now,
                )
            else:
                dim = len(json.loads(str(latest["coefficients_json"])))
                vals = (restored_id, line_id, str(latest["rule_version"]), new_lock, 0.0, json.dumps([0.0] * dim), "0" * 20, 0, None, now)
            cur.execute("INSERT INTO tow_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)", vals)
            cur.execute(
                "INSERT INTO retract_receipts VALUES (?, ?, ?, ?, ?, ?, ?)",
                (retract_key, shard_id, line_id, str(latest["checkpoint_id"]), restored_id, new_lock, now),
            )
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise
        return RetractReceipt(retract_key, shard_id, line_id, str(latest["checkpoint_id"]), restored_id, new_lock, False, now)
