from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResidualReconciliation:
    """Pre-batch vs post-batch crystallinity residual audit report."""

    sample_count: int
    total_weight: float
    pre_rmse: float
    post_rmse: float
    post_mae: float
    max_abs_residual: float
    weighted_bias: float
    weight_conserved: bool
    improvement_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_count": self.sample_count,
            "total_weight": round(self.total_weight, 8),
            "pre_rmse": round(self.pre_rmse, 8),
            "post_rmse": round(self.post_rmse, 8),
            "post_mae": round(self.post_mae, 8),
            "max_abs_residual": round(self.max_abs_residual, 8),
            "weighted_bias": round(self.weighted_bias, 10),
            "weight_conserved": self.weight_conserved,
            "improvement_ratio": round(self.improvement_ratio, 6),
        }


@dataclass(frozen=True)
class ModeOutcome:
    """Calibration outcome from one execution topology (single/micro/merged/shuffled/sharded)."""

    mode_name: str
    active_count: int
    total_weight: float
    moments_digest: str
    intercept: float
    coefficients: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "mode_name": self.mode_name,
            "active_count": self.active_count,
            "total_weight": self.total_weight,
            "moments_digest": self.moments_digest,
            "intercept": self.intercept,
            "coefficients": list(self.coefficients),
        }


@dataclass(frozen=True)
class FiveModeParityReport:
    """Equivalence check across five execution and partitioning modes."""

    rule_version: str
    tolerance: float
    all_equivalent: bool
    max_weight_diff: float
    max_moment_diff: float
    digests_identical: bool
    modes: tuple[ModeOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "tolerance": self.tolerance,
            "all_equivalent": self.all_equivalent,
            "max_weight_diff": self.max_weight_diff,
            "max_moment_diff": self.max_moment_diff,
            "digests_identical": self.digests_identical,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency quantile, and peak memory metrics for linear scaling checks."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p50_ms: float
    p95_ms: float
    peak_memory_kb: float
    scaling_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p50_ms": round(self.p50_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "scaling_ratio": round(self.scaling_ratio, 3),
        }
