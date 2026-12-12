from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

FEATURE_ORDER: tuple[str, ...] = (
    "steam_temp_c",
    "steam_pressure_kpa",
    "draw_ratio",
    "residence_sec",
    "tow_denier",
    "moisture_pct",
)


@dataclass(frozen=True)
class TowSample:
    """Single PAN precursor tow telemetry sample from a steam stretching zone."""

    sample_id: str
    line_id: str
    zone_id: str
    spinneret_id: str
    timestamp_ms: int
    features: Mapping[str, float | None]
    crystallinity_pct: float | None = None
    sample_weight: float = 1.0
    is_padding: bool = False
    regime_tag: str = "standard"

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id, "line_id": self.line_id, "zone_id": self.zone_id,
            "spinneret_id": self.spinneret_id, "timestamp_ms": self.timestamp_ms,
            "features": dict(self.features), "crystallinity_pct": self.crystallinity_pct,
            "sample_weight": self.sample_weight, "is_padding": self.is_padding,
            "regime_tag": self.regime_tag,
        }


@dataclass(frozen=True)
class IntakeWindow:
    """Temporal and zone filter window for tow sampling intake."""

    start_ms: int
    end_ms: int
    allowed_zones: tuple[str, ...] = ()
    drop_empty_zones: bool = True

    def contains_timestamp(self, timestamp_ms: int) -> bool:
        return self.start_ms <= timestamp_ms <= self.end_ms

    def allows_zone(self, zone_id: str) -> bool:
        return not self.allowed_zones or zone_id in self.allowed_zones


@dataclass(frozen=True)
class MaskedRecord:
    """Canonicalized sample with explicit mask state and ordered feature values."""

    canonical_key: tuple[str, str, int, str, str]
    canonical_key_str: str
    sample: TowSample
    active: bool
    mask_reason: str
    effective_weight: float
    ordered_values: tuple[float | None, ...]


@dataclass(frozen=True)
class MicroBatchShard:
    """Deterministic micro-batch shard holding masked and active records."""

    shard_id: str
    shard_index: int
    records: tuple[MaskedRecord, ...]
    valid_count: int
    masked_count: int
    canonical_digest: str

    def active_records(self) -> tuple[MaskedRecord, ...]:
        return tuple(rec for rec in self.records if rec.active)


@dataclass(frozen=True)
class IntakeBatchResult:
    """Summary and shards emitted by tow intake preprocessing."""

    shards: tuple[MicroBatchShard, ...]
    total_received: int
    window_clipped: int
    padding_masked: int
    empty_zone_masked: int
    duplicate_dropped: int
    valid_records: int
    canonical_order_keys: tuple[str, ...] = field(default_factory=tuple)

    def all_records(self) -> tuple[MaskedRecord, ...]:
        return tuple(rec for shard in self.shards for rec in shard.records)

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "shard_count": len(self.shards), "total_received": self.total_received,
            "window_clipped": self.window_clipped, "padding_masked": self.padding_masked,
            "empty_zone_masked": self.empty_zone_masked, "duplicate_dropped": self.duplicate_dropped,
            "valid_records": self.valid_records,
        }
