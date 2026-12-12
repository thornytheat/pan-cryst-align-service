from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    FEATURE_ORDER,
    IntakeBatchResult,
    IntakeWindow,
    MaskedRecord,
    MicroBatchShard,
    TowSample,
)

PADDING_PREFIXES: tuple[str, ...] = ("PAD_", "DUMMY_", "EMPTY_")
EMPTY_ZONE_TOKENS: frozenset[str] = frozenset({"NONE", "NULL", "EMPTY", "IDLE"})


def build_canonical_key(sample: TowSample) -> tuple[str, str, int, str, str]:
    """Construct total-order key independent of arrival or batch grouping."""
    return (
        sample.line_id.strip(),
        sample.zone_id.strip(),
        int(sample.timestamp_ms),
        sample.spinneret_id.strip(),
        sample.sample_id.strip(),
    )


def format_canonical_key(key: tuple[str, str, int, str, str]) -> str:
    return f"{key[0]}|{key[1]}|{key[2]:016d}|{key[3]}|{key[4]}"


def _is_padding_sample(sample: TowSample) -> bool:
    upper_id = sample.sample_id.strip().upper()
    if sample.is_padding or any(upper_id.startswith(p) for p in PADDING_PREFIXES):
        return True
    return not math.isfinite(sample.sample_weight) or sample.sample_weight <= 0.0


def _is_empty_zone(sample: TowSample, feature_order: tuple[str, ...]) -> bool:
    zone = sample.zone_id.strip()
    if not zone or zone.upper() in EMPTY_ZONE_TOKENS:
        return True
    return all(sample.features.get(name) is None for name in feature_order)


def _compute_shard_digest(records: Sequence[MaskedRecord]) -> str:
    hasher = hashlib.sha256()
    for rec in sorted((r for r in records if r.active), key=lambda r: r.canonical_key):
        hasher.update(f"{rec.canonical_key_str}|w={rec.effective_weight:.12g}|".encode("utf-8"))
    return hasher.hexdigest()[:16]


class TowIntakeService:
    """Ingests multi-zone tow telemetry, masks pad/empty slots, and builds shards."""

    def __init__(self, feature_order: tuple[str, ...] = FEATURE_ORDER) -> None:
        self._feature_order = feature_order

    @property
    def feature_order(self) -> tuple[str, ...]:
        return self._feature_order

    def parse_samples(self, payloads: Iterable[Mapping[str, object]]) -> list[TowSample]:
        samples: list[TowSample] = []
        for idx, raw in enumerate(payloads):
            src = raw.get("features") if isinstance(raw.get("features"), Mapping) else raw
            feats = {n: (None if src.get(n) is None else float(src[n])) for n in self._feature_order}
            cryst = raw.get("crystallinity_pct")
            samples.append(TowSample(
                sample_id=str(raw.get("sample_id", f"smp-{idx:05d}")),
                line_id=str(raw.get("line_id", "line-A")),
                zone_id=str(raw.get("zone_id", "zone-1")),
                spinneret_id=str(raw.get("spinneret_id", "spn-01")),
                timestamp_ms=int(raw.get("timestamp_ms", 0)),
                features=feats,
                crystallinity_pct=None if cryst is None else float(cryst),
                sample_weight=float(raw.get("sample_weight", 1.0)),
                is_padding=bool(raw.get("is_padding", False)),
                regime_tag=str(raw.get("regime_tag", "standard")),
            ))
        return samples

    def clip_and_mask(
        self,
        samples: Sequence[TowSample],
        window: IntakeWindow | None = None,
    ) -> tuple[list[MaskedRecord], dict[str, int]]:
        stats = {
            "total_received": len(samples), "window_clipped": 0, "padding_masked": 0,
            "empty_zone_masked": 0, "duplicate_dropped": 0, "valid_records": 0,
        }
        keyed = sorted(((build_canonical_key(s), s) for s in samples), key=lambda x: x[0])
        seen_ids: set[str] = set()
        records: list[MaskedRecord] = []

        for key, sample in keyed:
            if window is not None:
                if not window.contains_timestamp(sample.timestamp_ms):
                    stats["window_clipped"] += 1
                    continue
                if sample.zone_id.strip() and not window.allows_zone(sample.zone_id.strip()):
                    stats["window_clipped"] += 1
                    continue
            ordered = tuple(sample.features.get(n) for n in self._feature_order)
            key_str = format_canonical_key(key)
            if _is_padding_sample(sample):
                stats["padding_masked"] += 1
                records.append(MaskedRecord(key, key_str, sample, False, "padding_slot", 0.0, ordered))
                continue
            if _is_empty_zone(sample, self._feature_order) and (window is None or window.drop_empty_zones):
                stats["empty_zone_masked"] += 1
                records.append(MaskedRecord(key, key_str, sample, False, "empty_zone", 0.0, ordered))
                continue
            if sample.sample_id in seen_ids:
                stats["duplicate_dropped"] += 1
                continue
            seen_ids.add(sample.sample_id)
            stats["valid_records"] += 1
            records.append(MaskedRecord(key, key_str, sample, True, "active", float(sample.sample_weight), ordered))
        return records, stats

    def _build_shards(self, chunks: Sequence[tuple[MaskedRecord, ...]], prefix: str) -> tuple[MicroBatchShard, ...]:
        shards: list[MicroBatchShard] = []
        for idx, chunk in enumerate(chunks):
            valid = sum(1 for r in chunk if r.active)
            shards.append(MicroBatchShard(
                shard_id=f"{prefix}-{idx:04d}", shard_index=idx, records=chunk,
                valid_count=valid, masked_count=len(chunk) - valid,
                canonical_digest=_compute_shard_digest(chunk),
            ))
        return tuple(shards)

    def partition_micro_batches(
        self, records: Sequence[MaskedRecord], batch_size: int = 16, shard_prefix: str = "shard",
    ) -> tuple[MicroBatchShard, ...]:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        chunks = [tuple(records[i : i + batch_size]) for i in range(0, len(records), batch_size)]
        return self._build_shards(chunks, shard_prefix)

    def partition_by_shard_count(
        self, records: Sequence[MaskedRecord], shard_count: int, shard_prefix: str = "shard",
    ) -> tuple[MicroBatchShard, ...]:
        if shard_count <= 0:
            raise ValueError("shard_count must be a positive integer")
        buckets: list[list[MaskedRecord]] = [[] for _ in range(shard_count)]
        for idx, rec in enumerate(records):
            buckets[idx % shard_count].append(rec)
        return self._build_shards([tuple(b) for b in buckets if b], shard_prefix)

    def ingest(
        self,
        samples: Sequence[TowSample],
        window: IntakeWindow | None = None,
        batch_size: int = 16,
        shard_count: int | None = None,
        shard_prefix: str = "shard",
    ) -> IntakeBatchResult:
        records, stats = self.clip_and_mask(samples, window=window)
        shards = (
            self.partition_by_shard_count(records, shard_count=shard_count, shard_prefix=shard_prefix)
            if shard_count is not None
            else self.partition_micro_batches(records, batch_size=batch_size, shard_prefix=shard_prefix)
        )
        order_keys = tuple(rec.canonical_key_str for rec in records if rec.active)
        return IntakeBatchResult(shards=shards, canonical_order_keys=order_keys, **stats)
