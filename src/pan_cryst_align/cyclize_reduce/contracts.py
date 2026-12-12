from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShardMoments:
    """Anchor-shifted high-precision sufficient moments for one tow shard."""

    shard_id: str
    rule_version: str
    dim: int
    active_count: int
    total_weight_dec: str
    anchor_x_dec: tuple[str, ...]
    anchor_y_dec: str
    sum_wx_shifted_dec: tuple[str, ...]
    sum_wxx_shifted_dec: tuple[tuple[str, ...], ...]
    sum_wxy_shifted_dec: tuple[str, ...]
    sum_wy_shifted_dec: str
    sum_wyy_shifted_dec: str
    canonical_digest: str

    def is_empty(self) -> bool:
        return self.active_count == 0


@dataclass(frozen=True)
class ReducedSufficientStats:
    """Finalized batch-invariant sufficient statistics across merged shards."""

    rule_version: str
    dim: int
    active_count: int
    total_weight: float
    mean_x: tuple[float, ...]
    var_x: tuple[float, ...]
    mean_y: float
    var_y: float
    xtx_centered_dec: tuple[tuple[str, ...], ...]
    xty_centered_dec: tuple[str, ...]
    mean_x_dec: tuple[str, ...]
    mean_y_dec: str
    total_weight_dec: str
    moments_digest: str

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version, "dim": self.dim,
            "active_count": self.active_count, "total_weight": self.total_weight,
            "mean_x": list(self.mean_x), "var_x": list(self.var_x),
            "mean_y": self.mean_y, "var_y": self.var_y, "moments_digest": self.moments_digest,
        }


@dataclass(frozen=True)
class ScalarOffsetSummary:
    """High-precision scalar summary verifying resistance to large-offset cancellation."""

    count: int
    total_weight: float
    mean: float
    variance: float
    std: float
    mean_dec: str
    variance_dec: str
    digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "count": self.count, "total_weight": self.total_weight, "mean": self.mean,
            "variance": self.variance, "std": self.std, "digest": self.digest,
        }
