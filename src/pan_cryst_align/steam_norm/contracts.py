from __future__ import annotations

from dataclasses import dataclass

from pan_cryst_align.tow_intake.contracts import FEATURE_ORDER


@dataclass(frozen=True)
class NormRuleSpec:
    """Versioned normalization specification for steam stretching telemetry."""

    rule_version: str
    feature_names: tuple[str, ...] = FEATURE_ORDER
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, 99999.0)
    variance_floor: float = 1e-18
    extreme_exp_threshold: int = 80
    clip_z_abs: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version, "feature_names": list(self.feature_names),
            "sentinel_values": list(self.sentinel_values), "variance_floor": self.variance_floor,
            "extreme_exp_threshold": self.extreme_exp_threshold, "clip_z_abs": self.clip_z_abs,
        }


@dataclass(frozen=True)
class ChannelScale:
    """Fitted normalization scale for a single steam-zone channel."""

    feature_name: str
    valid_count: int
    sentinel_count: int
    mean_scaled_dec: str
    std_scaled_dec: str
    scale_exp: int
    zero_variance: bool
    extreme_scaled: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name, "valid_count": self.valid_count,
            "sentinel_count": self.sentinel_count, "mean_scaled_dec": self.mean_scaled_dec,
            "std_scaled_dec": self.std_scaled_dec, "scale_exp": self.scale_exp,
            "zero_variance": self.zero_variance, "extreme_scaled": self.extreme_scaled,
        }


@dataclass(frozen=True)
class NormalizedRecord:
    """Normalized tow record carrying high-precision feature representations."""

    canonical_key_str: str
    sample_id: str
    line_id: str
    zone_id: str
    spinneret_id: str
    timestamp_ms: int
    rule_version: str
    active: bool
    norm_features: tuple[float, ...]
    norm_features_dec: tuple[str, ...]
    valid_feature_mask: tuple[bool, ...]
    target_y: float | None
    target_y_dec: str | None
    base_weight: float
    regime_tag: str
    raw_features: tuple[float | None, ...]


@dataclass(frozen=True)
class NormBatchReport:
    """Output of fitting and normalizing a batch of masked tow records."""

    rule_version: str
    channels: tuple[ChannelScale, ...]
    records: tuple[NormalizedRecord, ...]
    total_sentinels_isolated: int
    zero_variance_channels: tuple[str, ...]
    extreme_scaled_channels: tuple[str, ...]

    def active_records(self) -> tuple[NormalizedRecord, ...]:
        return tuple(rec for rec in self.records if rec.active)

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version, "record_count": len(self.records),
            "active_count": sum(1 for rec in self.records if rec.active),
            "total_sentinels_isolated": self.total_sentinels_isolated,
            "zero_variance_channels": list(self.zero_variance_channels),
            "extreme_scaled_channels": list(self.extreme_scaled_channels),
        }
