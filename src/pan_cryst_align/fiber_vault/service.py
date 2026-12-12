from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import threading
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
    is_active INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL,
    rule_seq INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS tow_checkpoints (
    checkpoint_id TEXT PRIMARY KEY, line_id TEXT NOT NULL, rule_version TEXT NOT NULL,
    lock_version INTEGER NOT NULL, intercept REAL NOT NULL, coefficients_json TEXT NOT NULL,
    moments_digest TEXT NOT NULL, active_count INTEGER NOT NULL, status TEXT NOT NULL,
    parent_checkpoint_id TEXT, created_at_ms INTEGER NOT NULL,
    origin_checkpoint_id TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_ckpt_line_lock ON tow_checkpoints(line_id, lock_version);
CREATE TABLE IF NOT EXISTS commit_receipts (
    batch_key TEXT PRIMARY KEY, checkpoint_id TEXT NOT NULL, line_id TEXT NOT NULL,
    lock_version INTEGER NOT NULL, rule_version TEXT NOT NULL, payload_hash TEXT NOT NULL,
    shard_ids_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL,
    applied_as_active INTEGER NOT NULL DEFAULT 1, active_rule_version TEXT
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

# Checkpoint statuses:
#   active      - currently effective calibration for the line (exactly one per line)
#   superseded  - was active once, replaced by a newer commit; still a valid restore source
#   stale       - committed under a rule older than the then-active checkpoint's rule;
#                 recorded for audit but never becomes active and never restores
#   rolled_back - invalidated by a late-shard retraction


def _now_ms() -> int:
    return int(time.time() * 1000)


def _payload_hash(line_id: str, weights: CalibrationWeights, shard_ids: Sequence[str]) -> str:
    raw = json.dumps(
        {"line_id": line_id, "rv": weights.rule_version, "d": weights.moments_digest, "s": sorted(shard_ids)},
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class FiberVaultService:
    """SQLite WAL transactional store for rules, checkpoints, receipts, and rollbacks.

    A single shared connection is guarded by a re-entrant lock so concurrent
    HTTP handler threads can never interleave ``BEGIN``/``COMMIT``/``ROLLBACK``
    sequences (the root cause of ``cannot start a transaction within a
    transaction`` crashes). All writes are serialized, which matches SQLite's
    own writer serialization and therefore costs no throughput.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._closed = False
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
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        """Add post-v1 columns to databases created by older releases."""
        self._ensure_column("rule_versions", "rule_seq", "rule_seq INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("commit_receipts", "applied_as_active", "applied_as_active INTEGER NOT NULL DEFAULT 1")
        self._ensure_column("commit_receipts", "active_rule_version", "active_rule_version TEXT")
        self._ensure_column("tow_checkpoints", "origin_checkpoint_id", "origin_checkpoint_id TEXT")
        # Backfill rule recency for pre-existing rules in first-seen order.
        rows = self._conn.execute(
            "SELECT rule_version FROM rule_versions WHERE rule_seq = 0 ORDER BY created_at_ms ASC, rule_version ASC"
        ).fetchall()
        if rows:
            max_seq = int(
                self._conn.execute("SELECT COALESCE(MAX(rule_seq), 0) FROM rule_versions").fetchone()[0]
            )
            for row in rows:
                max_seq += 1
                self._conn.execute(
                    "UPDATE rule_versions SET rule_seq = ? WHERE rule_version = ?",
                    (max_seq, str(row[0])),
                )

    def _ensure_column(self, table: str, column: str, ddl: str) -> None:
        cols = {str(r[1]) for r in self._conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def register_rule(self, spec: NormRuleSpec, activate: bool = True) -> RuleVersionRecord:
        now, spec_json = _now_ms(), json.dumps(spec.to_dict(), sort_keys=True)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                if activate:
                    cur.execute("UPDATE rule_versions SET is_active = 0;")
                cur.execute(
                    "INSERT INTO rule_versions(rule_version, spec_json, is_active, created_at_ms, rule_seq) "
                    "VALUES (?, ?, ?, ?, (SELECT COALESCE(MAX(rule_seq), 0) + 1 FROM rule_versions)) "
                    "ON CONFLICT(rule_version) DO UPDATE SET spec_json=excluded.spec_json, "
                    "is_active=CASE WHEN excluded.is_active=1 THEN 1 ELSE rule_versions.is_active END",
                    (spec.rule_version, spec_json, int(activate), now),
                )
                seq = int(
                    cur.execute(
                        "SELECT rule_seq FROM rule_versions WHERE rule_version = ?", (spec.rule_version,)
                    ).fetchone()["rule_seq"]
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
        return RuleVersionRecord(spec.rule_version, spec_json, activate, now, seq)

    def list_rules(self) -> list[RuleVersionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT rule_version, spec_json, is_active, created_at_ms, rule_seq "
                "FROM rule_versions ORDER BY rule_seq ASC, rule_version ASC"
            ).fetchall()
            return [RuleVersionRecord(str(r[0]), str(r[1]), bool(r[2]), int(r[3]), int(r[4])) for r in rows]

    def get_active_rule(self) -> RuleVersionRecord | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT rule_version, spec_json, is_active, created_at_ms, rule_seq "
                "FROM rule_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            return None if r is None else RuleVersionRecord(str(r[0]), str(r[1]), True, int(r[3]), int(r[4]))

    def _resolve_rule_seq(self, cur: sqlite3.Cursor, rule_version: str, now_ms: int) -> int:
        """Return the recency sequence of a rule, auto-registering unknown ones as inactive."""
        row = cur.execute("SELECT rule_seq FROM rule_versions WHERE rule_version = ?", (rule_version,)).fetchone()
        if row is not None:
            return int(row["rule_seq"])
        cur.execute(
            "INSERT INTO rule_versions(rule_version, spec_json, is_active, created_at_ms, rule_seq) "
            "VALUES (?, ?, 0, ?, (SELECT COALESCE(MAX(rule_seq), 0) + 1 FROM rule_versions))",
            (rule_version, json.dumps({"rule_version": rule_version}), now_ms),
        )
        return int(
            cur.execute("SELECT rule_seq FROM rule_versions WHERE rule_version = ?", (rule_version,)).fetchone()["rule_seq"]
        )

    def _to_ckpt(self, r: sqlite3.Row) -> CheckpointRecord:
        return CheckpointRecord(
            str(r["checkpoint_id"]), str(r["line_id"]), str(r["rule_version"]), int(r["lock_version"]),
            float(r["intercept"]), tuple(float(v) for v in json.loads(str(r["coefficients_json"]))),
            str(r["moments_digest"]), int(r["active_count"]), str(r["status"]),
            None if r["parent_checkpoint_id"] is None else str(r["parent_checkpoint_id"]),
            int(r["created_at_ms"]),
            None if r["origin_checkpoint_id"] is None else str(r["origin_checkpoint_id"]),
        )

    def get_active_checkpoint(self, line_id: str) -> CheckpointRecord | None:
        with self._lock:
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
        with self._lock:
            return [self._to_ckpt(r) for r in self._conn.execute(sql, args).fetchall()]

    def commit_checkpoint(
        self, batch_key: str, line_id: str, weights: CalibrationWeights, active_count: int,
        shard_ids: Sequence[str], expected_lock_version: int | None = None, payload_hash: str | None = None,
    ) -> CommitReceipt:
        p_hash, now = payload_hash or _payload_hash(line_id, weights, shard_ids), _now_ms()
        with self._lock:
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
                        bool(old["applied_as_active"]),
                        None if old["active_rule_version"] is None else str(old["active_rule_version"]),
                    )

                commit_seq = self._resolve_rule_seq(cur, weights.rule_version, now)

                active_rule = cur.execute(
                    "SELECT c.rule_version AS rv, r.rule_seq AS seq FROM tow_checkpoints c "
                    "LEFT JOIN rule_versions r ON r.rule_version = c.rule_version "
                    "WHERE c.line_id = ? AND c.status = 'active' ORDER BY c.lock_version DESC LIMIT 1",
                    (line_id,),
                ).fetchone()
                active_seq = -1 if active_rule is None else int(active_rule["seq"] if active_rule["seq"] is not None else -1)
                # Old-rule weights must never topple a newer-rule active checkpoint.
                stale = active_rule is not None and commit_seq < active_seq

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
                if stale:
                    status = "stale"
                    active_rv: str | None = str(active_rule["rv"])
                else:
                    cur.execute("UPDATE tow_checkpoints SET status = 'superseded' WHERE line_id = ? AND status = 'active'", (line_id,))
                    status = "active"
                    active_rv = weights.rule_version
                cur.execute(
                    "INSERT INTO tow_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (ckpt_id, line_id, weights.rule_version, new_lock, float(weights.intercept),
                     json.dumps(list(weights.coefficients)), weights.moments_digest, int(active_count),
                     status, parent_id, now),
                )
                uniq_shards = tuple(dict.fromkeys(shard_ids))
                for sid in uniq_shards:
                    cur.execute(
                        "INSERT INTO shard_ledger VALUES (?, ?, ?, ?, 0, ?) ON CONFLICT(shard_id) DO UPDATE SET "
                        "checkpoint_id=excluded.checkpoint_id, parent_checkpoint_id=excluded.parent_checkpoint_id, retracted=0",
                        (sid, line_id, ckpt_id, parent_id, now),
                    )
                cur.execute(
                    "INSERT INTO commit_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (batch_key, ckpt_id, line_id, new_lock, weights.rule_version, p_hash,
                     json.dumps(list(uniq_shards)), now, int(not stale), active_rv),
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
        return CommitReceipt(
            batch_key, ckpt_id, line_id, new_lock, weights.rule_version, p_hash,
            False, uniq_shards, now, not stale, active_rv,
        )

    def retract_shard(
        self, retract_key: str, shard_id: str, expected_lock_version: int | None = None,
    ) -> RetractReceipt:
        now = _now_ms()
        with self._lock:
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
                line_id, aff_ckpt = str(ledger["line_id"]), str(ledger["checkpoint_id"])

                latest = cur.execute(
                    "SELECT * FROM tow_checkpoints WHERE line_id = ? ORDER BY lock_version DESC LIMIT 1", (line_id,)
                ).fetchone()
                if latest is None:
                    raise RetractionNotFoundError(f"No checkpoints found for line '{line_id}'")
                cur_lock = int(latest["lock_version"])
                if expected_lock_version is not None and cur_lock != expected_lock_version:
                    raise OptimisticLockError(f"Optimistic lock mismatch on retract '{line_id}': expected {expected_lock_version}, actual {cur_lock}")

                # Invalidate the checkpoint that owns the retracted shard together
                # with every restore-copy derived from it (origin chain), so a
                # rolled-back calibration can never resurface through a copy.
                cur.execute("UPDATE shard_ledger SET retracted = 1 WHERE shard_id = ?", (shard_id,))
                cur.execute(
                    "WITH RECURSIVE doomed(id) AS ("
                    "  SELECT checkpoint_id FROM tow_checkpoints WHERE checkpoint_id = ?"
                    "  UNION "
                    "  SELECT c.checkpoint_id FROM tow_checkpoints c JOIN doomed d ON c.origin_checkpoint_id = d.id"
                    ") UPDATE tow_checkpoints SET status = 'rolled_back' "
                    "WHERE checkpoint_id IN (SELECT id FROM doomed)",
                    (aff_ckpt,),
                )

                # Deterministic survivor: the newest still-valid checkpoint. The result
                # depends only on the set of retracted shards, never on retraction order.
                survivor = cur.execute(
                    "SELECT * FROM tow_checkpoints WHERE line_id = ? AND status IN ('active', 'superseded') "
                    "ORDER BY lock_version DESC LIMIT 1",
                    (line_id,),
                ).fetchone()

                new_lock = cur_lock + 1
                restored_id = f"ckpt-{line_id}-v{new_lock:05d}"
                cur.execute("UPDATE tow_checkpoints SET status = 'superseded' WHERE line_id = ? AND status = 'active'", (line_id,))
                if survivor is not None:
                    vals = (
                        restored_id, line_id, str(survivor["rule_version"]), new_lock, float(survivor["intercept"]),
                        str(survivor["coefficients_json"]), str(survivor["moments_digest"]), int(survivor["active_count"]),
                        str(survivor["checkpoint_id"]), now, str(survivor["checkpoint_id"]),
                    )
                else:
                    dim = len(json.loads(str(latest["coefficients_json"])))
                    vals = (restored_id, line_id, str(latest["rule_version"]), new_lock, 0.0, json.dumps([0.0] * dim), "0" * 20, 0, None, now, None)
                cur.execute("INSERT INTO tow_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)", vals)
                cur.execute(
                    "INSERT INTO retract_receipts VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (retract_key, shard_id, line_id, str(latest["checkpoint_id"]), restored_id, new_lock, now),
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
        return RetractReceipt(retract_key, shard_id, line_id, str(latest["checkpoint_id"]), restored_id, new_lock, False, now)
