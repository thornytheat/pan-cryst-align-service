from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from pan_cryst_align.tow_intake.contracts import FEATURE_ORDER


@dataclass(frozen=True)
class ZonePhysicalBounds:
    """Physical operating envelopes for PAN steam-stretching chambers."""

    feature_limits: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "steam_temp_c": (95.0, 260.0),
            "steam_pressure_kpa": (110.0, 950.0),
            "draw_ratio": (1.05, 18.0),
            "residence_sec": (0.5, 180.0),
            "tow_denier": (0.4, 6.0),
            "moisture_pct": (0.1, 35.0),
        }
    )
    crystallinity_bounds: tuple[float, float] = (15.0, 92.0)

    @classmethod
    def from_config_dict(cls, cfg: Mapping[str, object]) -> ZonePhysicalBounds:
        limits: dict[str, tuple[float, float]] = {}
        for name in FEATURE_ORDER:
            entry = cfg.get(name)
            if isinstance(entry, Mapping):
                limits[name] = (float(entry["min"]), float(entry["max"]))
        cryst = cfg.get("crystallinity_pct")
        cryst_bounds = (
            (float(cryst["min"]), float(cryst["max"]))
            if isinstance(cryst, Mapping)
            else (15.0, 92.0)
        )
        return cls(feature_limits=limits, crystallinity_bounds=cryst_bounds)


@dataclass(frozen=True)
class GatePolicy:
    """Outlier down-weighting and high-orientation long-tail retention policy."""

    bounds: ZonePhysicalBounds = field(default_factory=ZonePhysicalBounds)
    feature_names: tuple[str, ...] = FEATURE_ORDER
    high_orientation_draw_min: float = 8.5
    high_orientation_pressure_min: float = 380.0
    outlier_mad_threshold: float = 3.5
    outlier_min_weight: float = 0.15
    long_tail_min_weight: float = 0.85
    spinneret_isolation_ratio: float = 0.55

    @classmethod
    def from_config_dict(cls, cfg: Mapping[str, object]) -> GatePolicy:
        return cls(
            bounds=ZonePhysicalBounds.from_config_dict(cfg),
            high_orientation_draw_min=float(cfg.get("high_orientation_draw_min", 8.5)),
            high_orientation_pressure_min=float(cfg.get("high_orientation_pressure_min", 380.0)),
            outlier_mad_threshold=float(cfg.get("outlier_mad_threshold", 3.5)),
            outlier_min_weight=float(cfg.get("outlier_min_weight", 0.15)),
            long_tail_min_weight=float(cfg.get("long_tail_min_weight", 0.85)),
        )


@dataclass(frozen=True)
class RecordGateDecision:
    """Per-sample physical and statistical gating decision."""

    sample_id: str
    spinneret_id: str
    zone_id: str
    decision: str
    original_weight: float
    gated_weight: float
    robust_score: float
    reason: str


@dataclass(frozen=True)
class GateBatchResult:
    """Aggregated gating decisions and adjusted sample weights."""

    decisions: tuple[RecordGateDecision, ...]
    weight_map: Mapping[str, float]
    accepted_count: int
    downweighted_count: int
    long_tail_retained_count: int
    rejected_bounds_count: int
    isolated_spinnerets: tuple[str, ...]

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "total_evaluated": len(self.decisions),
            "accepted_count": self.accepted_count,
            "downweighted_count": self.downweighted_count,
            "long_tail_retained_count": self.long_tail_retained_count,
            "rejected_bounds_count": self.rejected_bounds_count,
            "isolated_spinnerets": list(self.isolated_spinnerets),
        }
